# Operator fusion: Qwen2.5-7B-Instruct on vLLM

- GPU: `ecs.gn7t-c16g1.4xlarge` (1x A10 24 GB, sm86), max_model_len=8192, bf16
- run tag: `fusion-v8`
- arms: `eager` (fusion off (eager, no compile, no cudagraph)), `inductor` (torch.compile only (vLLM fused kernels disabled)), `fused` (fusion on (-O2, fused kernels + Inductor passes + cudagraph))
- baseline = `eager`, treatment = `fused`

### Server startup cost

Fusion is not free: `-O2` compiles 28 layers and captures CUDA graphs before the first request can be served.

| arm | seconds to first successful completion |
|---|---|
| eager | 80.1 |
| inductor | 100.1 |
| fused | 100.1 |

## 1. Accuracy (lm-eval over the deployed endpoint)

Same weights, same tokenizer, same prompts. Only the serving configuration differs. Temperature 0, seed 1234, 400 samples per task.

| task | metric | eager | inductor | fused | fused - baseline (pp) |
|---|---|---|---|---|---|
| arc_easy | acc_norm,none | 91.25 | 91.25 | 91.25 | +0.00 |
| arc_challenge | acc_norm,none | 65.25 | 65.00 | 65.25 | +0.00 |
| hellaswag | acc_norm,none | 69.25 | 69.50 | 69.00 | -0.25 |
| winogrande | acc,none | 78.00 | 78.00 | 77.75 | -0.25 |
| gsm8k | exact_match,strict-match | 75.75 | 75.00 | 75.25 | -0.50 |

**Accuracy verdict: held** - worst task -0.50 pp, within the 2.0 pp budget. This is the expected result: fusion changes *how* the same bf16 math is scheduled, not what it computes.

## 2. Throughput and latency (`vllm bench serve`)

Median of 3 runs after a discarded warmup, `--ignore-eos` so every arm generates the same token count.

### workload `decode` (small batch, long output - decode-bound)

prompts=200 in=128 out=512 concurrency=32

| metric | eager | inductor | fused | fused vs baseline |
|---|---|---|---|---|
| output tok/s | 1128.1 [1112.2-1135.0] | 1269.8 [1268.8-1273.1] | 1272.5 [1270.0-1273.8] | +12.8% |
| total tok/s | 1410.1 [1390.2-1418.7] | 1587.3 [1586.0-1591.4] | 1590.6 [1587.5-1592.2] | +12.8% |
| req/s | 2.203 [2.172-2.217] | 2.480 [2.478-2.487] | 2.485 [2.480-2.488] | +12.8% |
| TTFT p50 (ms) | 539.9 [469.3-658.4] | 478.7 [477.4-496.9] | 477.6 [476.7-513.8] | +11.5% |
| TTFT p99 (ms) | 640.7 [627.2-877.7] | 880.5 [865.6-894.7] | 878.2 [861.8-879.1] | -37.1% |
| TPOT p50 (ms) | 24.51 [24.50-24.72] | 21.82 [21.80-21.86] | 21.52 [21.45-21.66] | +12.2% |
| TPOT p99 (ms) | 25.49 [25.35-26.02] | 22.72 [22.71-22.75] | 22.69 [22.64-22.70] | +11.0% |
| ITL p50 (ms) | 24.36 [24.18-24.39] | 21.12 [21.11-21.13] | 21.08 [21.08-21.08] | +13.5% |
| E2EL p50 (ms) | 13102.8 [12978.8-13293.6] | 11709.9 [11709.5-11715.1] | 11694.5 [11668.8-11695.8] | +10.7% |

### workload `prefill` (large input - prefill-bound)

prompts=64 in=4096 out=64 concurrency=8

| metric | eager | inductor | fused | fused vs baseline |
|---|---|---|---|---|
| output tok/s | 61.0 [61.0-61.0] | 63.1 [63.1-63.2] | 63.1 [63.0-63.1] | +3.4% |
| total tok/s | 3967.3 [3965.9-3967.6] | 4104.3 [4100.9-4105.1] | 4101.0 [4094.1-4101.6] | +3.4% |
| req/s | 0.954 [0.953-0.954] | 0.987 [0.986-0.987] | 0.986 [0.984-0.986] | +3.4% |
| TTFT p50 (ms) | 2206.0 [2205.8-2206.6] | 2151.3 [2148.7-2153.1] | 2142.8 [2140.9-2150.0] | +2.9% |
| TTFT p99 (ms) | 6743.1 [6733.0-6747.5] | 6549.0 [6541.9-6553.4] | 6551.7 [6546.1-6553.0] | +2.8% |
| TPOT p50 (ms) | 97.88 [97.85-97.88] | 94.33 [94.23-94.33] | 94.68 [94.60-94.74] | +3.3% |
| TPOT p99 (ms) | 117.55 [117.50-117.61] | 113.43 [113.19-113.58] | 113.86 [113.74-113.93] | +3.1% |
| ITL p50 (ms) | 23.67 [23.62-23.68] | 22.06 [22.05-22.07] | 22.08 [22.07-22.09] | +6.7% |
| E2EL p50 (ms) | 8375.8 [8373.4-8376.9] | 8094.1 [8090.6-8099.5] | 8108.0 [8107.0-8123.8] | +3.2% |

## 3. Which fusions actually bound

Read out of the **serving process' own startup log** (`src/serve/extract_fusion.py`), which prints the resolved `compilation_config` at INFO on boot -- so this is the configuration of the process that served the traffic, not a second config built in a probe process and not the flags we passed.

`requested` = what the arm asked for. `resolved` = what vLLM's config resolution kept. `exercised` = whether the kernel can run on these weights at all.

| fusion | eager | inductor | fused | note |
|---|---|---|---|---|
| fused RMSNorm+residual kernel | no | no | **yes** | `vllm::fused_add_rms_norm`: one kernel and one HBM round trip instead of two |
| fused SiLU-Mul kernel | no | no | **yes** | `vllm::silu_and_mul`: one kernel instead of two plus a temporary |
| fuse_norm_quant (FP8) | no | no | inert | only binds on FP8 weights; inert on this bf16 run |
| fuse_act_quant (FP8) | no | no | inert | only binds on FP8 weights; inert on this bf16 run |
| enable_qk_norm_rope_fusion | no | no | inert | Qwen2.5 has no Q/K norm, nothing to match |
| CUDA graphs | NONE | FULL_AND_PIECEWISE | FULL_AND_PIECEWISE | FULL_AND_PIECEWISE at -O2, NONE under --enforce-eager |

| resolved config | eager | inductor | fused |
|---|---|---|---||
| compilation mode | NONE | VLLM_COMPILE | VLLM_COMPILE |
| cudagraph | NONE | FULL_AND_PIECEWISE | FULL_AND_PIECEWISE |
| compile backend | inductor | inductor | inductor |
| custom_ops | ['none'] | ['none'] | ['all', '+rotary_embedding'] |
| -O level | 0 | 2 | 2 |
| --enforce-eager | True | None | None |

## 4. Verdict

- **Decode-bound output throughput**: +12.8% in the good direction (fused vs. eager).
- **Prefill-bound total throughput**: +3.4% in the good direction.
- **Decode TTFT p50**: +11.5% in the good direction.
- **Accuracy: held**, worst task -0.50 pp (budget 2.0 pp).

**Attribution (decode workload, output tok/s):**
- compile+graphs alone (`eager` -> `inductor`): +12.6%
- fused kernels on top (`inductor` -> `fused`): +0.2%
- total (`eager` -> `fused`): +12.8%
