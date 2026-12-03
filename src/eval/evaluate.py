#!/usr/bin/env python3
"""Accuracy measurement: lm-eval over the arm's OpenAI-compatible endpoint.

Why the endpoint and not in-process `LLM`:

`HFLM` would load the weights a *second* time and run them through transformers
eager kernels -- measuring a model that is not the one being served, on a code
path the deployment does not use. `local-completions` sends every request
through the exact server (fused kernels, cudagraph, scheduler) under test, so
the accuracy number belongs to the arm.

Why these five tasks: their arrow caches are already on the mounted OSS volume,
so `HF_DATASETS_OFFLINE=1` holds. `arc_easy`/`arc_challenge`/`hellaswag`/
`winogrande` are 25/25/10/5-shot loglikelihood, `gsm8k` is 5-shot generative --
a mix matters because fusion bugs show up differently in prefill-only scoring
vs. actual decode.

Determinism: temperature 0, `--seed`, and no `--apply_chat_template`. Raw
completion scoring is used deliberately -- chat templating adds a tokenizer
version dependency to the measurement, and the arms all share one tokenizer so
it buys nothing here.

The result file is the harness's own `results_*.json`, copied verbatim plus a
small normalised sidecar. Keeping the raw file means a reviewer can re-derive
every number in the report.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.config import (BENCH_PREFIX, EVAL_BATCH_SIZE, EVAL_FEWSHOT,  # noqa: E402
                          EVAL_LIMIT, EVAL_SEED, EVAL_TASKS, MODEL_DIR,
                          MODEL_NAME, PRIMARY_METRIC, SERVE_PORT)
from common.io_utils import get_logger, write_json_atomic  # noqa: E402

LOG = get_logger("evaluate")


def run_lm_eval(arm: str, out_dir: Path, tasks: list[str],
                base_url: str) -> tuple[int, Path]:
    """Run lm-eval, one invocation per distinct --num_fewshot value.

    `--num_fewshot` is global, not per-task: passing `--num_fewshot arc_easy 25`
    makes argparse read "arc_easy" as the int value and die with
    `invalid int value: 'arc_easy'`. The tasks here need 25/25/10/5/5 shots, so
    they are grouped by shot count and run as separate invocations writing into
    the same output dir -- lm-eval merges per-invocation result files there.
    """
    raw_dir = out_dir / "metrics" / "lm_eval_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    # Generate local task definitions that point at the arrow files already on
    # disk. Every upstream lm-eval task resolves its dataset through the Hub,
    # which fails under HF_DATASETS_OFFLINE no matter how complete the cache is;
    # real evidence and the failed alternatives are in src/local_tasks.py.
    import local_tasks
    built = local_tasks.build(tasks)
    unusable = {t: v for t, v in built.items() if not v.endswith(".yaml")}
    if unusable:
        LOG.error("cannot build local task defs for %s -- eval would hit the Hub",
                  unusable)

    # One invocation per task, not per few-shot group. Each task's generated
    # yaml sits in its own directory because helper modules collide by name
    # (`utils.process_docs` exists in more than one task with different bodies),
    # and --include_path has to name that directory. A group spanning two tasks
    # cannot point at both, so tasks are the unit of invocation here; the
    # few-shot grouping that mattered earlier still holds inside each task.
    rc_all = 0
    for t in tasks:
        shots = EVAL_FEWSHOT.get(t, 0)
        group = [t]
        task_dir = Path(built.get(t, "")).parent
        argv = [sys.executable, "-m", "lm_eval",
                "run",
                # per-task dir: lm-eval resolves !function helpers relative to
                # the yaml, and two tasks both ship a `utils.py`
                "--include_path", str(task_dir),
                "--model", "local-completions",
                "--model_args",
                f"model={MODEL_NAME},base_url={base_url}/v1/completions,"
                f"tokenizer={MODEL_DIR},tokenizer_backend=huggingface,"
                f"num_concurrent=8,max_retries=3,timeout=180",
                "--tasks", ",".join(group),
                "--num_fewshot", str(shots),
                "--batch_size", str(EVAL_BATCH_SIZE),
                "--seed", str(EVAL_SEED),
                "--gen_kwargs", f"temperature=0,seed={EVAL_SEED}",
                "--output_path", str(raw_dir),
                "--log_samples"]
        if EVAL_LIMIT:
            argv += ["--limit", str(EVAL_LIMIT)]

        LOG.info("arm=%s lm-eval ({}shot) tasks=%s".format(shots), arm, group)
        t0 = time.time()
        proc = subprocess.run(argv, capture_output=True, text=True)
        (out_dir / "logs").mkdir(parents=True, exist_ok=True)
        (out_dir / "logs" / f"lm_eval_{arm}_{shots}shot.stdout.log").write_text(
            proc.stdout or "", encoding="utf-8")
        (out_dir / "logs" / f"lm_eval_{arm}_{shots}shot.stderr.log").write_text(
            proc.stderr or "", encoding="utf-8")
        LOG.info("arm=%s lm-eval %dshot rc=%d in %.0fs", arm, shots,
                 proc.returncode, time.time() - t0)
        if proc.returncode != 0:
            rc_all = proc.returncode
            LOG.error("lm-eval stderr tail:\n%s", "\n".join(
                (proc.stderr or "").strip().splitlines()[-60:]))
    return rc_all, raw_dir


def find_results(raw_dir: Path) -> list[Path]:
    """Every results_*.json produced for this arm, newest first.

    lm-eval is invoked once per distinct few-shot count, so each invocation
    writes its own results file. Taking only the newest one would silently drop
    four of the five tasks and leave the report claiming "n/a" for metrics that
    were in fact measured.
    """
    return sorted(raw_dir.rglob("results_*.json"),
                  key=lambda p: p.stat().st_mtime, reverse=True)


def normalise(results_paths: list[Path], arm: str, tasks: list[str]) -> dict:
    """Merge every per-invocation results file into one arm record.

    Files are walked newest-first and a task already seen is skipped, so a rerun
    supersedes an older attempt instead of being averaged with it.
    """
    merged: dict = {}
    sources: list[str] = []
    for p in results_paths:
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            LOG.warning("skipping unparsable results file %s", p)
            continue
        res = doc.get("results", {})
        added = [t for t in res if t not in merged]
        for t in added:
            merged[t] = res[t]
        if added:
            sources.append(f"{p.name}:+{len(added)}")

    out = {"arm": arm, "source_files": sources,
           "tasks": {}, "primary_metric": PRIMARY_METRIC}
    for t in tasks:
        if t not in merged:
            # Record the miss explicitly rather than omitting the key: the
            # report distinguishes "measured as n/a" from "never measured".
            out["tasks"][t] = {"metric": PRIMARY_METRIC.get(t), "value": None,
                               "stderr": None, "all_metrics": {},
                               "missing": True}
            continue
        r = merged[t]
        metric = PRIMARY_METRIC.get(t)
        val = r.get(metric) if metric else None
        if val is None:
            for k in ("acc_norm,none", "acc,none", "exact_match,strict-match",
                      "exact_match,flexible-extract"):
                if k in r:
                    metric, val = k, r[k]
                    break
        entry = {"metric": metric, "value": val,
                 "stderr": r.get(f"{metric}_stderr") if metric else None,
                 "alias": r.get("alias"), "n_samples": r.get("samples")}
        # Keep every reported metric so the report can show the whole picture
        # without re-running the harness.
        entry["all_metrics"] = {k: v for k, v in r.items()
                                if isinstance(v, (int, float))}
        out["tasks"][t] = entry
    out["date"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    return out


def evaluate_arm(arm: str, out_dir: Path, base_url: str,
                 tasks: list[str] | None = None) -> int:
    tasks = tasks or list(EVAL_TASKS)
    rc, raw_dir = run_lm_eval(arm, out_dir, tasks, base_url)
    results = find_results(raw_dir)
    if not results:
        LOG.error("arm=%s produced no results_*.json (rc=%d)", arm, rc)
        return 1

    norm = normalise(results, arm, tasks)
    # Keep every raw harness file next to the normalised sidecar so both travel
    # together to the bucket: the raw files are the audit trail.
    merged_dir = out_dir / "metrics" / "lm_eval_merged"
    merged_dir.mkdir(parents=True, exist_ok=True)
    for p_src in results:
        shutil.copyfile(p_src, merged_dir / f"{arm}__{p_src.name}")
    write_json_atomic(out_dir / "metrics" / f"accuracy_{arm}.json", norm)

    for t, e in norm["tasks"].items():
        LOG.info("arm=%s %-14s %-24s %s", arm, t, e["metric"],
                 "n/a" if e["value"] is None else f"{e['value']:.4f}")
    return 0 if rc == 0 else 1


def main_for_arm(arm: str, out_dir: Path, base_url: str) -> int:
    return evaluate_arm(arm, out_dir, base_url)


def main() -> int:
    arm = os.environ["ARM"]
    base_url = os.environ.get("BASE_URL", f"http://127.0.0.1:{SERVE_PORT}")
    out_dir = Path(os.environ.get("OUT_DIR", "/output"))
    tasks = [t for t in os.environ.get("EVAL_TASKS", ",".join(EVAL_TASKS)).split(",") if t]
    return evaluate_arm(arm, out_dir, base_url, tasks)


if __name__ == "__main__":
    raise SystemExit(main())