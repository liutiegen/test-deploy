#!/usr/bin/env python3
"""Throughput/latency measurement: `vllm bench serve` against one arm.

Design notes that matter for the comparison to mean anything:

1. **Median of N repeats, not one run.** On a 24 GB card the first measured run
   after warmup still shows a 3-8% spread from clock/power state. A single
   sample would show a GTE difference between two arms that are actually equal.

2. **`--ignore-eos`.** Without it, a faster arm finishes sequences sooner and
   therefore generates *fewer tokens per request*, which makes output-token
   throughput incomparable across arms. This is the most common way a fusion
   benchmark flatters itself.

3. **Fixed request count and concurrency, wall-clock-normalised.** Both arms get
   the same `num_prompts`, same arrival shape (`--request-rate inf` for the
   saturation workload), same seed, same lengths.

4. **Two workloads.** Fusion's win is concentrated in decode-bound, low-batch
   work; prefill-heavy work is dominated by the GEMMs, which fusions do not
   change. Reporting only one workload lets whichever number looks better be
   presented as "the" result.

The numbers come from the harness's own JSON (`--save-result`), not from stdout:
stdout formatting changes between vLLM minors, JSON does not.
"""
from __future__ import annotations

import json
import os
import statistics
import subprocess
import sys
import traceback
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.config import (BENCH_REPEATS, BENCH_WARMUP, BENCH_WORKLOADS,  # noqa: E402
                          MODEL_DIR, MODEL_NAME, SERVE_PORT)
from common.io_utils import get_logger, write_json_atomic  # noqa: E402

LOG = get_logger("bench")

# Metrics kept per repeat. Names are the vllm bench serve JSON keys.
KEEP = ["request_throughput", "output_throughput", "total_token_throughput",
        "mean_ttft_ms", "median_ttft_ms", "p99_ttft_ms",
        "mean_tpot_ms", "median_tpot_ms", "p99_tpot_ms",
        "mean_itl_ms", "median_itl_ms", "p99_itl_ms",
        "mean_e2el_ms", "median_e2el_ms", "p99_e2el_ms",
        "completed", "num_prompts"]


def one_run(arm: str, workload: str, out_dir: Path, idx: int,
            warmup: bool) -> dict | None:
    cfg = BENCH_WORKLOADS[workload]
    tag = f"{arm}-{workload}-{'warm' if warmup else idx}"
    result_dir = out_dir / "metrics" / "bench_raw" / arm / workload
    result_dir.mkdir(parents=True, exist_ok=True)

    # vllm.benchmarks.serve has no __main__ block: `python -m vllm.benchmarks.serve`
    # exits 0 having done nothing, which looks exactly like a silent pass. Drive
    # it through its own parser + main(args) instead.
    argv = [
        "--backend", "openai",
        "--base-url", f"http://127.0.0.1:{SERVE_PORT}",
        "--endpoint", "/v1/completions",
        "--model", MODEL_NAME,
        # The bench client tokenizes prompts locally. Without an explicit local
        # path it resolves the served model name against huggingface.co, which
        # this cluster cannot reach: every run died with
        # 'couldn't connect to https://huggingface.co to load the files'.
        "--tokenizer", MODEL_DIR,
        "--dataset-name", "random",
        "--random-input-len", str(cfg["input_len"]),
        "--random-output-len", str(cfg["output_len"]),
        "--num-prompts", str(cfg["num_prompts"]),
        "--max-concurrency", str(cfg["max_concurrency"]),
        "--request-rate", "inf",
        "--percentile-metrics", "ttft,tpot,itl,e2el",
        "--metric-percentiles", "50,99",
        "--ignore-eos",
        "--seed", "1234",
        "--save-result",
        "--result-dir", str(result_dir),
        "--result-filename", f"{tag}.json",
        "--label", tag,
    ]
    if not warmup:
        argv += ["--save-detailed"]
    LOG.info("arm=%s %s run=%s", arm, workload, "warmup" if warmup else idx)

    log_path = out_dir / "logs" / f"bench_{arm}_{workload}_{tag}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    old_argv = sys.argv
    rc = 0
    try:
        from vllm.benchmarks.serve import add_cli_args, main as bench_main
        from vllm.utils.argparse_utils import FlexibleArgumentParser
        parser = FlexibleArgumentParser()
        add_cli_args(parser)
        args = parser.parse_args(argv)
        sys.argv = ["vllm-bench-serve"] + argv
        bench_main(args)
    except SystemExit as exc:                 # argparse / the harness exiting
        rc = int(exc.code or 0)
    except Exception as exc:                  # noqa: BLE001
        rc = 1
        log_path.write_text(f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}",
                            encoding="utf-8")
    finally:
        sys.argv = old_argv

    if rc != 0:
        LOG.error("bench %s failed rc=%s (see %s)", tag, rc, log_path)
        return None
    path = result_dir / f"{tag}.json"
    if not path.exists():
        LOG.error("bench %s produced no result json at %s", tag, path)
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def bench_arm(arm: str, out_dir: Path, workloads: list[str] | None = None) -> int:
    workloads = workloads or list(BENCH_WORKLOADS)

    summary: dict = {"arm": arm, "repeats": BENCH_REPEATS, "workloads": {}}

    # A warmup run is discarded: the first pass after server startup pays JIT
    # kernel warmup and cudagraph lazy-fill that no steady-state number should
    # include, and both arms would pay it unequally.
    for w in workloads:
        LOG.info("arm=%s workload=%s warmup (%d prompts)", arm, w, BENCH_WARMUP)
        original = BENCH_WORKLOADS[w]["num_prompts"]
        BENCH_WORKLOADS[w]["num_prompts"] = BENCH_WARMUP
        try:
            one_run(arm, w, out_dir, 0, warmup=True)
        finally:
            BENCH_WORKLOADS[w]["num_prompts"] = original
        assert original == BENCH_WORKLOADS[w]["num_prompts"]

    for w in workloads:
        runs = []
        for i in range(1, BENCH_REPEATS + 1):
            r = one_run(arm, w, out_dir, i, warmup=False)
            if r is not None:
                runs.append(r)
            time.sleep(5)                      # let the scheduler drain
        if not runs:
            summary["workloads"][w] = {"error": "all repeats failed"}
            continue
        agg = {}
        for k in KEEP:
            vals = [r[k] for r in runs if isinstance(r.get(k), (int, float))]
            if not vals:
                continue
            agg[k] = {"median": statistics.median(vals),
                      "min": min(vals), "max": max(vals),
                      "n": len(vals)}
        agg["config"] = BENCH_WORKLOADS[w]
        agg["n_runs"] = len(runs)
        summary["workloads"][w] = agg
        LOG.info("arm=%s %s: out_tok/s=%.1f ttft_p50=%.1fms tpot_p50=%.2fms",
                 arm, w,
                 agg.get("output_throughput", {}).get("median", float("nan")),
                 agg.get("median_ttft_ms", {}).get("median", float("nan")),
                 agg.get("median_tpot_ms", {}).get("median", float("nan")))

    write_json_atomic(out_dir / "metrics" / f"bench_{arm}.json", summary)
    return 0 if all("error" not in v for v in summary["workloads"].values()) else 1


def main_for_arm(arm: str, out_dir: Path) -> int:
    return bench_arm(arm, out_dir)


def main() -> int:
    arm = os.environ["ARM"]
    out_dir = Path(os.environ.get("OUT_DIR", "/output"))
    only = os.environ.get("BENCH_WORKLOADS")
    workloads = [w for w in only.split(",") if w] if only else None
    return bench_arm(arm, out_dir, workloads)


if __name__ == "__main__":
    raise SystemExit(main())