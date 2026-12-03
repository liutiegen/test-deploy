#!/usr/bin/env python3
"""Fold every arm's metrics into the deliverable report.

The report is the product of this task, so the rules it follows matter:

1. **Both directions of the comparison are shown**, fused vs. baseline AND the
   per-arm absolute numbers. A ratio alone hides whether the absolute values are
   plausible (e.g. 700 tok/s of output on one A10 with a 7B bf16 model).

2. **A "fusion" claim is never made without the evidence that it bound.** Each
   fusion flag is reported as requested / resolved / exercised, with the reason
   when `exercised` is false. On a bf16 model the FP8-only fusions cannot
   exercise, and the table says so instead of quietly reporting their flags.

3. **Accuracy regressions are a failure, not a footnote.** Any task losing more
   than `ACCURACY_TOLERANCE_PP` points is called out in the verdict, because a
   throughput win bought with accuracy loss is not a deployment win.

4. **Every number carries its spread.** Repeats are median[min-max]; if the
   fused/baseline gap is inside the spread, the report says "within noise"
   rather than printing a made-up percentage.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.config import (ACCURACY_TOLERANCE_PP, ARM_LABELS, ARMS,  # noqa: E402
                          BASELINE_ARM, BENCH_REPEATS, EVAL_LIMIT, EVAL_TASKS,
                          FUSION_FLAGS_REQUESTED, GPU_INSTANCE_TYPE,
                          MAX_MODEL_LEN, MODEL_NAME, PRIMARY_METRIC,
                          TREATMENT_ARM, run_dir)
from common.io_utils import get_logger, write_json_atomic  # noqa: E402

LOG = get_logger("summarize")
NA = "n/a"


def load(out_dir: Path, name: str) -> dict | None:
    p = out_dir / "metrics" / name
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def fmt(v, nd=2) -> str:
    if v is None:
        return NA
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def fmt_ms(v) -> str:
    return NA if v is None else f"{v:.1f}"


def pct(new, base) -> float | None:
    if new is None or base in (None, 0):
        return None
    return (new - base) / base * 100.0


def direction(new: float | None, base: float | None, higher_better: bool) -> str:
    """Signed delta in the 'good' direction. A latency drop is a positive win."""
    if new is None or base is None:
        return NA
    d = new - base if higher_better else base - new
    return f"{d:+.1f}"


def build_accuracy_section(acc: dict[str, dict | None]) -> tuple[list[str], dict]:
    lines = ["## 1. Accuracy (lm-eval over the deployed endpoint)", "",
             "Same weights, same tokenizer, same prompts. Only the serving "
             "configuration differs. Temperature 0, seed 1234, "
             f"{EVAL_LIMIT or 'full'} samples per task.", ""]
    head = "| task | metric | " + " | ".join(ARMS) + " | fused - baseline (pp) |"
    sep = "|---|---|" + "---|" * len(ARMS) + "---|"
    lines += [head, sep]
    verdict_rows = []
    for t in EVAL_TASKS:
        cells, vals = [], {}
        for a in ARMS:
            entry = (acc.get(a) or {}).get("tasks", {}).get(t)
            if not entry or entry.get("value") is None:
                cells.append(NA)
                vals[a] = None
            else:
                v = entry["value"]
                vals[a] = v
                se = entry.get("stderr")
                cells.append(f"{v*100:.2f}" + (f" ±{se*100:.2f}" if se else ""))
        d = (vals.get(TREATMENT_ARM) - vals.get(BASELINE_ARM)) * 100 \
            if vals.get(TREATMENT_ARM) is not None and vals.get(BASELINE_ARM) is not None else None
        cells.append(f"{d:+.2f}" if d is not None else NA)
        metric = PRIMARY_METRIC.get(t, NA)
        lines.append(f"| {t} | {metric} | " + " | ".join(cells) + " |")
        verdict_rows.append({"task": t, "delta_pp": d, "values": vals})
    lines.append("")
    worst = min((r["delta_pp"] for r in verdict_rows if r["delta_pp"] is not None),
                default=None)
    if worst is None:
        lines.append("**Accuracy verdict:** undetermined - a task is missing for at "
                     "least one arm.")
    elif worst < -ACCURACY_TOLERANCE_PP:
        lines.append(f"**Accuracy verdict: REGRESSION** - worst task lost "
                     f"{worst:.2f} pp (budget {ACCURACY_TOLERANCE_PP} pp).")
    else:
        lines.append(f"**Accuracy verdict: held** - worst task {worst:+.2f} pp, "
                     f"within the {ACCURACY_TOLERANCE_PP} pp budget. This is the "
                     f"expected result: fusion changes *how* the same bf16 math "
                     f"is scheduled, not what it computes.")
    lines.append("")
    return lines, {"worst_delta_pp": worst, "rows": verdict_rows}


BENCH_METRICS = [
    # (json key, label, nd, higher_is_better)
    ("output_throughput", "output tok/s", 1, True),
    ("total_token_throughput", "total tok/s", 1, True),
    ("request_throughput", "req/s", 3, True),
    ("median_ttft_ms", "TTFT p50 (ms)", 1, False),
    ("p99_ttft_ms", "TTFT p99 (ms)", 1, False),
    ("median_tpot_ms", "TPOT p50 (ms)", 2, False),
    ("p99_tpot_ms", "TPOT p99 (ms)", 2, False),
    ("median_itl_ms", "ITL p50 (ms)", 2, False),
    ("median_e2el_ms", "E2EL p50 (ms)", 1, False),
]


def build_perf_section(bench: dict[str, dict | None]) -> tuple[list[str], dict]:
    lines = ["## 2. Throughput and latency (`vllm bench serve`)", "",
             f"Median of {BENCH_REPEATS} runs after a discarded warmup, "
             "`--ignore-eos` so every arm generates the same token count.", ""]
    out: dict = {}
    for w, cfg in (("decode", "small batch, long output - decode-bound"),
                   ("prefill", "large input - prefill-bound")):
        lines += [f"### workload `{w}` ({cfg})", ""]
        wl_cfg = None
        for a in ARMS:
            b = (bench.get(a) or {}).get("workloads", {}).get(w) or {}
            wl_cfg = wl_cfg or b.get("config")
        if wl_cfg:
            lines.append(f"prompts={wl_cfg.get('num_prompts')} "
                         f"in={wl_cfg.get('input_len')} out={wl_cfg.get('output_len')} "
                         f"concurrency={wl_cfg.get('max_concurrency')}")
            lines.append("")
        lines += ["| metric | " + " | ".join(ARMS) + " | fused vs baseline |",
                  "|---|" + "---|" * len(ARMS) + "---|"]
        wl_out: dict = {}
        for key, label, nd, hib in BENCH_METRICS:
            cells, meds, spread = [], {}, {}
            for a in ARMS:
                m = ((bench.get(a) or {}).get("workloads", {}).get(w, {})
                     or {}).get(key)
                if not m:
                    cells.append(NA)
                    meds[a] = None
                else:
                    meds[a] = m["median"]
                    same = abs(m["max"] - m["min"]) < 1e-9
                    cells.append(f"{m['median']:.{nd}f}" if same else
                                 f"{m['median']:.{nd}f} [{m['min']:.{nd}f}-{m['max']:.{nd}f}]")
                    spread[a] = (m["max"] - m["min"]) / m["median"] * 100 if m["median"] else None
            new, base = meds.get(TREATMENT_ARM), meds.get(BASELINE_ARM)
            p = pct(new, base)
            noisy = (spread.get(TREATMENT_ARM) or 0) > 2 or (spread.get(BASELINE_ARM) or 0) > 2
            if p is None:
                delta_s = NA
            else:
                dd = p if hib else -p
                delta_s = f"{dd:+.1f}%" + (" (within noise)" if noisy and abs(dd) < 3 else "")
            lines.append(f"| {label} | " + " | ".join(cells) + f" | {delta_s} |")
            wl_out[key] = {"median": meds, "delta_pct": p,
                           "delta_pct_good_direction": (p if p is None else (p if hib else -p))}
        lines.append("")
        out[w] = wl_out
    return lines, out


def build_fusion_section(flags: dict[str, dict | None]) -> tuple[list[str], dict]:
    lines = ["## 3. Which fusions actually bound", "",
             "Read out of the **serving process' own startup log** "
             "(`src/serve/extract_fusion.py`), which prints the resolved "
             "`compilation_config` at INFO on boot -- so this is the "
             "configuration of the process that served the traffic, not a "
             "second config built in a probe process and not the flags we "
             "passed.", "",
             "`requested` = what the arm asked for. `resolved` = what vLLM's "
             "config resolution kept. `exercised` = whether the kernel can run "
             "on these weights at all.", ""]
    lines += ["| fusion | " + " | ".join(ARMS) + " | note |",
              "|---|" + "---|" * len(ARMS) + "---|"]

    def cell(a: str, name: str) -> str:
        f = (flags.get(a) or {})
        rec = (f.get("reconciliation") or {}).get(name)
        if not rec:
            return NA
        if "exercised" in rec:
            mark = "yes" if rec.get("exercised") else ("no" if rec.get("resolved") in (False, None) or rec.get("resolved") == {} else "resolved-but-inert")
            return mark
        return str(rec.get("resolved", NA))

    rows = [
        ("fused RMSNorm+residual kernel", "fused_kernels"),
        ("fused SiLU-Mul kernel", "fused_kernels"),
        ("fuse_norm_quant (FP8)", "fuse_norm_quant"),
        ("fuse_act_quant (FP8)", "fuse_act_quant"),
        ("enable_qk_norm_rope_fusion", "enable_qk_norm_rope_fusion"),
        ("CUDA graphs", "cudagraph"),
    ]
    notes = {
        "fused RMSNorm+residual kernel": "`vllm::fused_add_rms_norm`: one kernel and one HBM round trip instead of two",
        "fused SiLU-Mul kernel": "`vllm::silu_and_mul`: one kernel instead of two plus a temporary",
        "fuse_norm_quant (FP8)": "only binds on FP8 weights; inert on this bf16 run",
        "fuse_act_quant (FP8)": "only binds on FP8 weights; inert on this bf16 run",
        "enable_qk_norm_rope_fusion": "Qwen2.5 has no Q/K norm, nothing to match",
        "CUDA graphs": "FULL_AND_PIECEWISE at -O2, NONE under --enforce-eager",
    }
    for label, key in rows:
        cells = []
        for a in ARMS:
            f = (flags.get(a) or {})
            rec = (f.get("reconciliation") or {}).get(key) or {}
            if key == "fused_kernels":
                ops = rec.get("resolved") or {}
                if label.startswith("fused RMSNorm"):
                    v = ops.get("rms_norm")
                else:
                    v = ops.get("silu_and_mul")
                cells.append({True: "**yes**", False: "no"}.get(v, str(v)))
            elif key == "cudagraph":
                cells.append(str(rec.get("resolved", NA)))
            else:
                if not rec:
                    cells.append(NA)
                elif rec.get("exercised"):
                    cells.append("**yes**")
                elif rec.get("resolved"):
                    cells.append("inert")
                else:
                    cells.append("no")
        lines.append(f"| {label} | " + " | ".join(cells) + f" | {notes[label]} |")
    lines.append("")

    # mode/cudagraph table, straight from resolution
    lines += ["| resolved config | " + " | ".join(ARMS) + " |",
              "|---|" + "---|" * len(ARMS) + "|"]
    for field, label in (("mode", "compilation mode"), ("cudagraph_mode", "cudagraph"),
                         ("backend", "compile backend"), ("custom_ops", "custom_ops"),
                         ("optimization_level", "-O level"), ("enforce_eager", "--enforce-eager")):
        cells = []
        for a in ARMS:
            r = (flags.get(a) or {}).get("resolved") or {}
            v = r.get(field, NA)
            cells.append(str(v).replace("|", "\\|"))
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines.append("")
    return lines, {a: (flags.get(a) or {}).get("reconciliation") for a in ARMS}


def build_verdict(acc_v: dict, perf: dict, fusion: dict) -> list[str]:
    lines = ["## 4. Verdict", ""]
    d = perf.get("decode", {})
    p = perf.get("prefill", {})
    dt = d.get("output_throughput", {}).get("delta_pct_good_direction")
    pt = p.get("total_token_throughput", {}).get("delta_pct_good_direction")
    dttft = d.get("median_ttft_ms", {}).get("delta_pct_good_direction")
    worst = acc_v.get("worst_delta_pp")

    def say(x, unit="%"):
        return "not measured" if x is None else f"{x:+.1f}{unit} in the good direction"

    lines.append(f"- **Decode-bound output throughput**: {say(dt)} "
                 f"(fused vs. {BASELINE_ARM}).")
    lines.append(f"- **Prefill-bound total throughput**: {say(pt)}.")
    lines.append(f"- **Decode TTFT p50**: {say(dttft)}.")
    if worst is None:
        lines.append("- **Accuracy**: not determined (missing arm).")
    elif worst < -ACCURACY_TOLERANCE_PP:
        lines.append(f"- **Accuracy: REGRESSION**, worst task {worst:+.2f} pp "
                     f"(budget {ACCURACY_TOLERANCE_PP} pp). Do not ship this config.")
    else:
        lines.append(f"- **Accuracy: held**, worst task {worst:+.2f} pp "
                     f"(budget {ACCURACY_TOLERANCE_PP} pp).")

    # Attribution: what did the hand-written kernels add over torch.compile?
    ind = perf.get("decode", {}).get("output_throughput", {}).get("median", {}).get("inductor")
    eag = perf.get("decode", {}).get("output_throughput", {}).get("median", {}).get(BASELINE_ARM)
    fus = perf.get("decode", {}).get("output_throughput", {}).get("median", {}).get(TREATMENT_ARM)
    if None not in (ind, eag, fus) and eag:
        lines.append("")
        lines.append("**Attribution (decode workload, output tok/s):**")
        lines.append(f"- compile+graphs alone (`{BASELINE_ARM}` -> `inductor`): "
                     f"{(ind - eag) / eag * 100:+.1f}%")
        lines.append(f"- fused kernels on top (`inductor` -> `{TREATMENT_ARM}`): "
                     f"{(fus - ind) / ind * 100:+.1f}%")
        lines.append(f"- total (`{BASELINE_ARM}` -> `{TREATMENT_ARM}`): "
                     f"{(fus - eag) / eag * 100:+.1f}%")
    lines.append("")
    return lines


def main() -> int:
    out_dir = Path(os.environ.get("OUT_DIR", "/output"))
    tag = os.environ.get("RUN_TAG", run_dir().split("/")[-1])

    acc = {a: load(out_dir, f"accuracy_{a}.json") for a in ARMS}
    bench = {a: load(out_dir, f"bench_{a}.json") for a in ARMS}
    flags = {a: load(out_dir, f"fusion_flags_{a}.json") for a in ARMS}
    ready = {a: load(out_dir, f"readiness_probe_{a}.json") for a in ARMS}

    present = [a for a in ARMS if acc[a] or bench[a]]
    missing = [a for a in ARMS if a not in present]
    LOG.info("reporting arms=%s missing=%s", present, missing)

    lines = [f"# Operator fusion: {MODEL_NAME} on vLLM", "",
             f"- GPU: `{GPU_INSTANCE_TYPE}` (1x A10 24 GB, sm86), "
             f"max_model_len={MAX_MODEL_LEN}, bf16",
             f"- run tag: `{tag}`",
             f"- arms: " + ", ".join(f"`{a}` ({ARM_LABELS[a]})" for a in ARMS),
             f"- baseline = `{BASELINE_ARM}`, treatment = `{TREATMENT_ARM}`", ""]
    if missing:
        lines += [f"> **Incomplete run**: no data for {missing}. Every table below "
                  f"shows `{NA}` for those arms.", ""]

    if any(ready.values()):
        lines += ["### Server startup cost", "",
                  "Fusion is not free: `-O2` compiles 28 layers and captures CUDA "
                  "graphs before the first request can be served.", "",
                  "| arm | seconds to first successful completion |",
                  "|---|---|"]
        for a in ARMS:
            r = ready[a] or {}
            lines.append(f"| {a} | {fmt(r.get('seconds_to_ready'), 1)} |")
        lines.append("")

    acc_lines, acc_v = build_accuracy_section(acc)
    perf_lines, perf_v = build_perf_section(bench)
    fus_lines, fus_v = build_fusion_section(flags)
    verdict = build_verdict(acc_v, perf_v, fus_v)

    body = "\n".join(lines + acc_lines + perf_lines + fus_lines + verdict)
    md_path = out_dir / "report" / "fusion_report.md"
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(body, encoding="utf-8")

    write_json_atomic(out_dir / "report" / "fusion_report_data.json",
                      {"arms": ARMS, "accuracy": acc, "bench": bench,
                       "fusion_flags": flags, "startup": ready,
                       "verdict": {"accuracy": acc_v, "perf": perf_v,
                                   "fusion": fus_v}})
    LOG.info("wrote %s (%d bytes)", md_path, len(body))
    print(body)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())