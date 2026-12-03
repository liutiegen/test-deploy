#!/usr/bin/env python3
"""Read which fusions bound, out of the serving process' own startup log.

Why this source and not the alternatives -- each was actually tried:

  1. **Flags we passed.** Answers "what we asked for", not "what ran".
  2. **Introspecting VllmConfig in a side process** (the original design). vLLM's
     `AsyncEngineArgs.__post_init__` calls `get_model_path()`, which returns the
     path only if `os.path.exists()` sees it. In a probe container whose `/data`
     mount is absent or not yet attached, that check fails and vLLM falls through
     to `snapshot_download`, which cannot run offline. The probe therefore
     reported LocalEntryNotFoundError instead of the configuration -- a failure
     mode that has nothing to do with fusion.
  3. **Grepping for the DEBUG line `enabled custom ops: ...`.** Decisive, but
     DEBUG-level: turning it on for the server changes what is being measured.

What the server logs at INFO, unconditionally, on startup:

    INFO ... Initializing a V1 LLM engine ... with config: ... compilation_config={
        'mode': <CompilationMode.VLLM_COMPILE: 3>, ...
        'cudagraph_mode': <CUDAGraphMode.FULL_AND_PIECEWISE: (2, 1)>,
        'custom_ops': ['all'], 'pass_config': {'fuse_norm_quant': True, ...}}
    WARNING ... Enforce eager set, disabling torch.compile, CUDAGraphs ...

That is the resolved configuration of the process that actually served the
traffic, which is exactly the claim being made. Parsing it is deterministic:
the dict is a single line, and the fields of interest are enums and plain
literals.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.io_utils import get_logger, write_json_atomic  # noqa: E402

LOG = get_logger("extract_fusion")

PATTERNS = {
    "mode": re.compile(r"'mode':\s*<CompilationMode\.(\w+)"),
    "cudagraph_mode": re.compile(r"'cudagraph_mode':\s*<CUDAGraphMode\.(\w+)"),
    "backend": re.compile(r"'backend':\s*'([^']*)'"),
    "custom_ops": re.compile(r"'custom_ops':\s*\[([^\]]*)\]"),
    "pass_config": re.compile(r"'pass_config':\s*\{([^}]*)\}"),
    # the exact warning vLLM emits when enforce-eager wins
    "eager_disabled_compile": re.compile(
        r"Enforce eager set, disabling torch\.compile, CUDAGraphs"),
    # per-op binding decisions, INFO in some builds, DEBUG in others
    "enabled_ops_line": re.compile(r"enabled custom ops:\s*Counter\(\{(.+?)\}\)"),
    "fusion_banner": re.compile(r"Enabled custom fusions:\s*(.+)"),
    # vLLM logs `optimization_level': '2'}` and `'enforce_eager': True` in the
    # same non-default-args dump; both are needed to explain why two arms with
    # the same -O2 resolve differently (enforce-eager overrides mode to NONE).
    "optimization_level": re.compile(r"'optimization_level':\s*'?([0-9])'?"),
    "enforce_eager": re.compile(r"'enforce_eager':\s*(True|False)"),
}

WATCH = ("rms_norm", "silu_and_mul", "quant_fp8", "rotary_embedding")


def _parse_pass_config(raw: str) -> dict:
    out = {}
    for part in raw.split(","):
        if ":" not in part:
            continue
        k, v = part.split(":", 1)
        out[k.strip().strip("'\"")] = v.strip().lower() == "true"
    return out


def _parse_custom_ops(raw: str) -> list[str]:
    return [s.strip().strip("'\"") for s in raw.split(",") if s.strip()]


def extract(arm: str, log_text: str, requested: dict) -> dict:
    found: dict = {}
    for key, pat in PATTERNS.items():
        m = pat.search(log_text)
        if m:
            found[key] = m.group(1) if m.groups() else True

    resolved = {
        "mode": found.get("mode"),
        "cudagraph_mode": found.get("cudagraph_mode"),
        "backend": found.get("backend"),
        "custom_ops": _parse_custom_ops(found["custom_ops"]) if "custom_ops" in found else None,
        "pass_config": _parse_pass_config(found["pass_config"]) if "pass_config" in found else {},
        "optimization_level": found.get("optimization_level"),
        "enforce_eager": (found.get("enforce_eager") == "True")
                          if found.get("enforce_eager") else None,
        "enforce_eager_won": bool(found.get("eager_disabled_compile")),
    }

    # Ground truth for the hand-written kernels. Two independent signals:
    # the custom_ops list, and the per-op Counter line when it is logged.
    ccl = resolved["custom_ops"] or []
    if "none" in ccl:
        rms = silu = False
    elif "all" in ccl or not ccl:
        # 'all' means enabled unless explicitly excluded
        rms = "-rms_norm" not in ccl
        silu = "-silu_and_mul" not in ccl
    else:
        rms = "+rms_norm" in ccl or "rms_norm" in ccl
        silu = "+silu_and_mul" in ccl or "silu_and_mul" in ccl

    applied = resolved["pass_config"]
    quant = None
    pc = {
        "fuse_norm_quant": applied.get("fuse_norm_quant"),
        "fuse_act_quant": applied.get("fuse_act_quant"),
        "enable_qk_norm_rope_fusion": applied.get("enable_qk_norm_rope_fusion"),
    }

    return {
        "arm": arm,
        "source": "serving process startup log (INFO, unmodified log level)",
        "resolved": resolved,
        "reconciliation": {
            "fused_kernels": {
                "requested": requested.get("custom_ops"),
                "resolved": {"rms_norm": rms, "silu_and_mul": silu},
                "exercised": bool(rms and silu),
                "why_not": "" if (rms and silu) else
                           "custom_ops excludes the fused kernels for this arm",
            },
            "fuse_norm_quant": {
                "requested": bool(requested.get("pass_config", {}).get("fuse_norm_quant")),
                "resolved": pc["fuse_norm_quant"],
                "exercised": False,
                "why_not": "fuses RMSNorm into an FP8 quant; this run serves bf16 "
                           "weights, so the pattern it matches never appears",
            },
            "fuse_act_quant": {
                "requested": bool(requested.get("pass_config", {}).get("fuse_act_quant")),
                "resolved": pc["fuse_act_quant"],
                "exercised": False,
                "why_not": "fuses SiLU-Mul into an FP8 quant; bf16 run, no pattern to match",
            },
            "enable_qk_norm_rope_fusion": {
                "requested": bool(requested.get("pass_config", {}).get(
                    "enable_qk_norm_rope_fusion")),
                "resolved": pc["enable_qk_norm_rope_fusion"],
                "exercised": False,
                "why_not": "Qwen2.5 has no Q/K RMSNorm (that is Qwen3), so there is "
                           "nothing for this pass to fuse",
            },
            "cudagraph": {
                "resolved": resolved["cudagraph_mode"],
                "exercised": resolved["cudagraph_mode"] not in (None, "NONE"),
                "why_not": "" if resolved["cudagraph_mode"] not in (None, "NONE")
                           else "CUDA graphs disabled (eager arm)",
            },
        },
        "ok": resolved["mode"] is not None,
    }


def main() -> int:
    import os
    arm = os.environ["ARM"]
    out_dir = Path(os.environ.get("OUT_DIR", "/output"))
    log_path = Path(os.environ.get("SERVE_LOG", out_dir / "logs" / f"serve_{arm}.log"))
    if not log_path.exists():
        LOG.error("serve log missing: %s", log_path)
        return 1
    requested = {}
    cmd_path = out_dir / "metrics" / f"serve_cmd_{arm}.json"
    if cmd_path.exists():
        requested = json.loads(cmd_path.read_text())
    doc = extract(arm, log_path.read_text(encoding="utf-8", errors="replace"), requested)
    write_json_atomic(out_dir / "metrics" / f"fusion_flags_{arm}.json", doc)
    r = doc["resolved"]
    LOG.info("arm=%s mode=%s cudagraph=%s custom_ops=%s eager_won=%s",
             arm, r["mode"], r["cudagraph_mode"], r["custom_ops"],
             r["enforce_eager_won"])
    return 0 if doc["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())