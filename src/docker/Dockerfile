# One image for every mode (serve / probe / evaluate / bench / summarize).
#
# Base is vLLM 0.34.0's own OpenAI-server image, already mirrored into this ACR
# instance by artifact subscription rule crasr-38x338pagxitp3jb
# (docker.m.daocloud.io/vllm/vllm-openai:v0.34.0). Building on the vendor image
# rather than `pip install vllm` into a CUDA base is deliberate: vLLM ships
# precompiled kernels bound to one exact torch build, and the fast path
# (fused_add_rms_norm, silu_and_mul, attention backends) is exactly what this
# task measures. A hand-rolled stack would put "did fusion help?" and "did my
# kernel build differ?" in the same number.
#
# FROM must use the -VPC registry host: the ACR build machine sits inside the ACR
# VPC and the public host fails there with `tls: bad certificate`.
FROM test-acr-business-registry-vpc.cn-shanghai.cr.aliyuncs.com/test-llm-compressor/test:v0.34.0

ARG PIP_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple/
ARG DEBIAN_FRONTEND=noninteractive

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HUB_OFFLINE=1 \
    HF_DATASETS_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_HOME=/tmp/hf \
    # Writable staging dir, NOT the read-only mount: datasets writes a .lock
    # beside every dataset it opens, and an OSS ReadOnlyMany mount makes that
    # fail with Errno 30. src/stage_datasets.py fills this at container start.
    HF_DATASETS_CACHE=/tmp/hf_ds_cache \
    TOKENIZERS_PARALLELISM=false \
    VLLM_CACHE_ROOT=/tmp/vllm_cache \
    PATH=/usr/local/bin:$PATH

# The base image ships `python3` only. Assert it instead of adding a `python`
# shim: any later step that assumes `python` should fail loudly at build time,
# not silently at 3am inside a pod.
RUN python3 -V \
 && python3 -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda)" \
 && python3 -c "import vllm; print('vllm', vllm.__version__)"

# 1) Extras the vendor image does not carry. Versions are pinned to brackets that
#    are compatible with vLLM 0.34.0's own constraints (transformers
#    >=5.16.1,<5.23.0; tokenizers >=0.23.3) -- installing transformers unpinned
#    silently resolves to a version vLLM rejects at import.
#    lm-eval[api] pulls what local-completions needs (tenacity). Without it every
#    eval invocation dies with ModuleNotFoundError on the first request -- after
#    the GPU node is already billing. `tenacity` is also listed explicitly so a
#    future extra-name change cannot silently drop it.
RUN pip3 install --no-cache-dir -i ${PIP_INDEX} \
        "transformers>=5.16.1,<5.23.0" \
        "lm-eval[api]==0.4.13" \
        "tenacity" \
        "sacrebleu" \
        "datasets" \
        "pyyaml" \
        "numpy<3"

# 2) Assert the measurement contract. A silent minor bump in a scoring library
#    can move a benchmark number, and comparability is the whole point of the run.
RUN python3 - <<'PY'
import importlib.metadata as m
want = {"vllm": "0.34.0", "lm-eval": "0.4.13", "transformers": "5."}
bad = []
for pkg, prefix in want.items():
    try:
        got = m.version(pkg)
    except m.PackageNotFoundError:
        bad.append(f"{pkg}: missing"); continue
    print(f"{pkg}=={got}")
    if not got.startswith(prefix):
        bad.append(f"{pkg}: expected {prefix}*, got {got}")
if bad:
    raise SystemExit("dependency assertion failed: " + "; ".join(bad))
PY

# 3) Deep-import assertion. `import lm_eval` succeeding while the vLLM backend
#    class moved is the failure that otherwise only surfaces after a GPU node is
#    billing. Nothing here may touch CUDA: the build host has no driver.
RUN python3 - <<'PY'
import importlib
checks = [("vllm", "LLM"),
          ("vllm.config.compilation", "CompilationConfig"),
          ("vllm.config.compilation", "PassConfig"),
          ("vllm.engine.arg_utils", "AsyncEngineArgs"),
          ("vllm.model_executor.custom_op", "op_registry"),
          ("vllm.benchmarks.serve", "main"),
          ("lm_eval", None),
          ("lm_eval.models.openai_completions", "LocalCompletionsAPI"),
          ("datasets", None), ("yaml", None)]
for mod, attr in checks:
    m = importlib.import_module(mod)
    if attr:
        getattr(m, attr)
    print("import ok:", mod, attr or "")
PY

COPY src/ /workspace/src/
WORKDIR /workspace

# Mount points must exist before the CSI driver mounts over them: a missing
# parent directory makes the OSS fuse mount fail with an unhelpful error.
RUN mkdir -p /data /output /bench_cache /tmp/hf /tmp/vllm_cache

# Fail the build if the orchestration code cannot even resolve its own arms and
# flags. This is the cheapest possible defence against shipping a broken image
# to a GPU node.
RUN MODE=selftest python3 /workspace/src/entrypoint.py

ENTRYPOINT ["python3", "/workspace/src/entrypoint.py"]
CMD []