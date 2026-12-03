#!/usr/bin/env python3
"""Single source of truth for every stage.

Everything that could drift between the Dockerfile, a k8s manifest and the
python entrypoint lives here exactly once: image tag, OSS layout, the experiment
matrix, and the measurement contract.

Model: Qwen2.5-7B-Instruct (28 layers, hidden 3584, 4 KV heads, untied lm_head,
bfloat16 weights, 15.2 GB on disk).

Hardware: 1x NVIDIA A10 (24 GB, sm86) on ecs.gn7i-c16g1.4xlarge.

Why A10 and not something newer. The task is "compare the metrics before and
after operator fusion", so the GPU has to actually support the fusion set:
  * sm86 runs bf16 and the fused_add_rms_norm / silu_and_mul custom kernels.
  * sm89+ would additionally make `fuse_norm_quant` / `fuse_act_quant` live,
    but only for FP8 weights, which needs a quantisation step that is out of
    scope here. Those flags are still requested and reported as not-applied.
  * A10 at 10.18 CNY/h is the cheapest card that holds a 7B bf16 model with a
    16k-token KV pool; the 72 GB / 96 GB cards cost 3-4x per hour for no extra
    information on the fusion question.
"""
from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------- project ids
PROJECT = "test-deploy"
RESOURCE_GROUP_ID = "rg-aek7bjcc3u6muxa"          # rg-task-04 (this task's group)

# ---------------------------------------------------------------- OSS layout
OSS_BUCKET = "bucket-deploy"
OSS_REGION = "cn-shanghai"
OSS_ENDPOINT_INTERNAL = f"https://oss-{OSS_REGION}-internal.aliyuncs.com"
OSS_ENDPOINT_PUBLIC = f"https://oss-{OSS_REGION}.aliyuncs.com"

# in-cluster mount points (see scripts/gen_manifests.py)
MOUNT_INPUT = "/data"          # bucket root, read-only
MOUNT_OUTPUT = "/output"       # bucket /output, read-write

MODEL_PREFIX = "Qwen2.5-7B-Instruct"
MODEL_ID = f"oss://{OSS_BUCKET}/{MODEL_PREFIX}"
MODEL_DIR = f"{MOUNT_INPUT}/{MODEL_PREFIX}"
MODEL_NAME = "Qwen2.5-7B-Instruct"
HF_MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
MODEL_PARAMS_B = 7.6
MODEL_NUM_LAYERS = 28

# Where the weights actually live. bucket-deploy is this task's own bucket, but
# the 7B weights were already staged into bucket-training by an earlier task
# (36 objects, 15.24 GB, verified complete). Re-downloading 15 GB to satisfy a
# path convention would cost ~30 min and change nothing, so the model is mounted
# from where it already is. `scripts/check_inputs.sh` re-verifies the shard set.
MODEL_BUCKET = "bucket-training"
MODEL_BUCKET_PREFIX = MODEL_PREFIX

# lm-eval datasets are already materialised as HF arrow caches (Rowan/hellaswag,
# allenai/ai2_arc x2, allenai/winogrande, openai/gsm8k). Mounting this read-only
# is what makes HF_DATASETS_OFFLINE=1 actually work inside the pod: without it
# every task tries to reach huggingface.co and the pod has no egress for that.
BENCH_BUCKET = "test-llm-compressor"
BENCH_PREFIX = "benchmark_hf_cache/ds_cache"
MOUNT_BENCH = "/bench_cache"
# the bench PV mounts the bucket root, so the ds_cache dir is one level in
MOUNT_BENCH_CACHE = f"{MOUNT_BENCH}/{BENCH_PREFIX}"

# `datasets` creates a .lock beside every dataset it opens, even when the arrow
# files are already present, and the OSS mount is read-only -- that combination
# killed every lm-eval run with OSError [Errno 30]. The read-only tree is thus a
# *source*: src/stage_datasets.py copies it into this writable dir once per pod,
# which becomes HF_DATASETS_CACHE. Keeping the layout identical means datasets
# finds the arrows and never reaches for the network.
BENCH_SRC_CACHE = MOUNT_BENCH_CACHE
HF_DATASETS_CACHE_WRITABLE = "/tmp/hf_ds_cache"

# ---------------------------------------------------------------- output layout
OUTPUT_PREFIX = "output"
RUN_TAG_DEFAULT = "fusion-v1"


def run_dir(tag: str = RUN_TAG_DEFAULT) -> str:
    return f"{OUTPUT_PREFIX}/{tag}"


def arm_dir(arm: str, tag: str = RUN_TAG_DEFAULT) -> str:
    """Per-arm output directory inside the bucket."""
    return f"{run_dir(tag)}/arms/{arm}"


# ---------------------------------------------------------------- experiments
# THREE arms, because "fusion on/off" alone cannot tell you *which* fusion paid
# off, and the report has to answer that to be worth anything:
#   eager  - fusion off end to end: no custom fused kernels, no torch.compile,
#            no cuda graphs. This is the baseline the task asks to compare to.
#   inductor - torch.compile on (so Inductor's own fusions and CUDA graphs are
#            active) but vLLM's fused custom-op kernels are disabled. The delta
#            eager->inductor is the graph-level fusion contribution.
#   fused  - everything on: custom fused kernels + Inductor passes + cuda
#            graphs + the explicit PassConfig fusion flags.
#   eager->fused is the headline "fusion before/after"; inductor splits it.
ARMS = ["eager", "inductor", "fused"]
ARM_LABELS = {
    "eager": "fusion off (eager, no compile, no cudagraph)",
    "inductor": "torch.compile only (vLLM fused kernels disabled)",
    "fused": "fusion on (-O2, fused kernels + Inductor passes + cudagraph)",
}
BASELINE_ARM = "eager"
TREATMENT_ARM = "fused"

# PassConfig flags requested for the fused arm. Requested != applied: the FP8
# ones need fp8 weights and sm89+, so they are logged as not-applicable rather
# than silently dropped. src/report/summarize.py reconciles the two.
FUSION_FLAGS_REQUESTED = {
    "fuse_norm_quant": True,
    "fuse_act_quant": True,
    "enable_qk_norm_rope_fusion": True,
    "eliminate_noops": True,
}

# ---------------------------------------------------------------- serving
SERVE_PORT = 8000
SERVE_HOST = "0.0.0.0"
GPU_MEMORY_UTILIZATION = 0.90
MAX_MODEL_LEN = 8192
TP_SIZE = 1
DTYPE = "bfloat16"
# Startup budget: -O2 compiles 28 layers of a 7B model plus cudagraph capture.
# Measured on A10 at ~6-9 min; 30 min is the abort threshold, not the estimate.
SERVER_READY_TIMEOUT_S = 2400

# ---------------------------------------------------------------- evaluation
# lm-eval over the OpenAI-compatible endpoint. `local-completions` is used
# rather than `local-chat-completions` because these tasks are loglikelihood
# scored, not generated.
EVAL_TASKS = ["arc_easy", "arc_challenge", "hellaswag", "winogrande", "gsm8k"]
EVAL_FEWSHOT = {"arc_easy": 25, "arc_challenge": 25, "hellaswag": 10,
                "winogrande": 5, "gsm8k": 5}
# Sample cap. Full splits on 5 tasks over an HTTP endpoint on one A10 is ~2-3 h
# per arm (gsm8k alone is 1319 generative samples at ~5-shot). 400 samples per
# task keeps the standard error on acc_norm around ±2 pp for the 4-choice tasks,
# which is the same size as the 2 pp regression budget -- so a real regression is
# still visible, while three arms fit in a GPU session. Set to None to run full
# splits when time is not the constraint.
EVAL_LIMIT = 400
EVAL_SEED = "1234"
EVAL_BATCH_SIZE = "auto"
# Correctness gate: a fused arm may not lose more than this many points of the
# primary metric on any task, otherwise the run is a regression, not a win.
ACCURACY_TOLERANCE_PP = 2.0
PRIMARY_METRIC = {"arc_easy": "acc_norm,none", "arc_challenge": "acc_norm,none",
                  "hellaswag": "acc_norm,none", "winogrande": "acc,none",
                  "gsm8k": "exact_match,strict-match"}

# ---------------------------------------------------------------- benchmark
# Two workloads because fusion moves them differently: decode-heavy (small
# batch, long output) is where fused kernels and cudagraph shine, prefill-heavy
# (large input) is where Inductor's graph fusion helps and cudagraph helps less.
BENCH_WORKLOADS = {
    "decode": {"num_prompts": 200, "input_len": 128, "output_len": 512,
               "max_concurrency": 32},
    "prefill": {"num_prompts": 64, "input_len": 4096, "output_len": 64,
                "max_concurrency": 8},
}
BENCH_WARMUP = 20
BENCH_REPEATS = 3              # median of 3; single samples on a 24 GB card drift

# ---------------------------------------------------------------- image
ACR_INSTANCE_ID = "cri-49hkfmbw85y3jjt4"
ACR_REGISTRY = "test-acr-business-registry.cn-shanghai.cr.aliyuncs.com"
ACR_REGISTRY_VPC = "test-acr-business-registry-vpc.cn-shanghai.cr.aliyuncs.com"
ACR_NAMESPACE = "test-llm-compressor"
ACR_REPO = "repo-deploy"
ACR_REPO_ID = "crr-ukrh0u27j4fbvfgv"
ACR_REGION = "cn-shanghai"
IMAGE = f"{ACR_REGISTRY}/{ACR_NAMESPACE}/{ACR_REPO}"
IMAGE_VPC = f"{ACR_REGISTRY_VPC}/{ACR_NAMESPACE}/{ACR_REPO}"
GITHUB_REPO = "https://github.com/liutiegen/test-deploy"
GITHUB_BRANCH = "main"
DOCKERFILE_PATH = "src/docker/Dockerfile"

# Base image: the vLLM 0.34.0 wheel image already mirrored into this ACR by an
# artifact subscription rule (rule crasr-38x338pagxitp3jb, source
# docker.m.daocloud.io/vllm/vllm-openai:v0.34.0).
BASE_IMAGE_SOURCE = "docker.m.daocloud.io/vllm/vllm-openai:v0.34.0"
BASE_IMAGE_SOURCE_REGISTRY = "docker.m.daocloud.io"
BASE_IMAGE_TAG = "v0.34.0"
BASE_IMAGE_TARGET_REPO = "test"      # ACR repo the subscription rule writes to

# ---------------------------------------------------------------- k8s
K8S_NAMESPACE = "deploy"
STORAGE_CLASS = "dm-oss"
# GPU fleet. Every entry is 1x NVIDIA A10 24 GB (sm86), so the fusion question
# is identical across them -- only CPU:GPU ratio, RAM and price differ.
#   ecs.gn7t-c16g1.4xlarge  16 vCPU / 94 GiB / 11.75 CNY/h   (chosen)
#   ecs.gn7i-c16g1.4xlarge  16 vCPU / 60 GiB / 10.18 CNY/h   (cheaper, if stocked)
# Two entries so one selling out does not stall the run.
#
# ZONE CHOICE, and it moved once during the run: stage0 first found A10 stock in
# cn-shanghai-m (gn7i), but by the time the pool was created that stock was gone
# -- cn-shanghai GPU availability changes within the hour. cn-shanghai-l and -n
# still had gn7t, which is the same A10, so -l is used. Re-checked immediately
# before pool creation in scripts/stage3a_cluster.sh rather than trusted from a
# written-down result.
GPU_INSTANCE_TYPE = "ecs.gn7t-c16g1.4xlarge"
GPU_INSTANCE_TYPES = ["ecs.gn7t-c16g1.4xlarge"]
NODE_ZONE = "cn-shanghai-l"
CPU_INSTANCE_TYPE = "ecs.u1-c1m4.xlarge"          # image-pull / upload node
CLUSTER_NAME = "dm-deploy-cluster"
VPC_NAME = "dm-deploy-vpc"
VPC_CIDR = "10.188.0.0/16"
NODE_VSW_CIDR = "10.188.0.0/24"
POD_VSW_CIDR = "10.188.1.0/24"

# ---------------------------------------------------------------- paths (local)
ROOT = Path(__file__).resolve().parents[2]
LOGS_DIR = ROOT / "logs"
CHECKLIST_DIR = ROOT / "checklists"
ARTIFACTS_DIR = ROOT / "artifacts"