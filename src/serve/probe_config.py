#!/usr/bin/env python3
"""Ask vLLM itself which fusions bound, instead of grepping its log.

Why this exists. "Did the fusion actually apply?" is the load-bearing question
of the whole task, and the two lazy ways to answer it are both wrong:

  * trust the flags we passed -> answers "what we asked for", not "what ran";
  * grep the startup log      -> the decisive lines (`enabled custom ops: ...`)
                                 are emitted at DEBUG level, and pinning the
                                 whole server to DEBUG for a benchmark changes
                                 the thing being measured.

So this builds the *same* `VllmConfig` the server would build, from the *same*
argv, and reads the resolved objects back:

  * `compilation_config.mode` / `.cudagraph_mode` / `.backend`
  * `compilation_config.pass_config` (the fusion flags, resolved)
  * `kernel_config` / op-registry-backed custom-op decisions, taken from the
    `CustomOp` classes themselves via `custom_op.is_custom_op_enabled(name)`

This runs on the GPU pod (it needs the platform object, not the GPU), takes a
few seconds, and writes `metrics/fusion_flags_<arm>.json`. `summarize.py`
reconciles `requested` against `applied`; anything requested-but-not-applied is
reported as such rather than counted as a win.
"""
from __future__ import annotations

import json
import os
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.io_utils import get_logger, write_json_atomic  # noqa: E402

LOG = get_logger("probe_config")

# Ops whose fusion is the subject of this experiment. Names match the
# @CustomOp.register(...) keys in vllm.model_executor.layers.{layernorm,activation}.
WATCH_OPS = ["rms_norm", "silu_and_mul", "rotary_embedding", "quant_fp8",
             "fused_add_rms_norm"]


def probe(arm: str) -> dict:
    out: dict = {"arm": arm, "source": "VllmConfig introspection"}
    try:
        from vllm.config.compilation import CompilationMode  # noqa: F401
        from vllm.engine.arg_utils import AsyncEngineArgs
        from vllm.model_executor.custom_op import op_registry
        from vllm.usage.usage_lib import UsageContext

        from serve.arms import build_serve_cmd
        argv, meta = build_serve_cmd(arm)
        # build_serve_cmd already puts MODEL_DIR (an absolute /data path) as the
        # positional model, so resolution never hits the network. Any bare HF id
        # reaching this point would make AsyncEngineArgs call snapshot_download
        # and fail offline -- which is exactly what the first run did.

        # Re-parse the exact argv the server will get: the only honest way to
        # observe the same resolution path, including defaults applied by
        # __post_init__ and the optimization-level table.
        import argparse
        import vllm.entrypoints.common.cli_args as cli_args
        from vllm.utils.argparse_utils import FlexibleArgumentParser

        parser = FlexibleArgumentParser()
        parser = cli_args.make_arg_parser(parser)
        args = parser.parse_args(argv[2:])          # drop "vllm serve"
        # AsyncEngineArgs.__post_init__ calls get_model_path(), which runs
        # snapshot_download even for an absolute path unless HF_HUB_OFFLINE
        # short-circuits it. Keep the env guard here too so a probe run never
        # depends on the pod's env being shaped a particular way, and pin
        # revision so the local snapshot is accepted as-is.
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        if getattr(args, "revision", None) is None:
            args.revision = "main"
        engine_args = AsyncEngineArgs.from_cli_args(args)
        cfg = engine_args.create_engine_config(
            usage_context=UsageContext.OPENAI_API_SERVER)

        cc = cfg.compilation_config
        out["resolved"] = {
            "mode": str(cc.mode),
            "cudagraph_mode": str(cc.cudagraph_mode),
            "backend": cc.backend,
            "custom_ops": list(cc.custom_ops),
            "optimization_level": str(cfg.optimization_level),
            "enforce_eager": bool(cfg.model_config.enforce_eager),
        }

        # pass_config: which of the requested fusion flags survived resolution.
        pc = cc.pass_config
        applied_flags = {}
        for f in ("fuse_norm_quant", "fuse_act_quant", "fuse_attn_quant",
                  "fuse_allreduce_rms", "enable_qk_norm_rope_fusion",
                  "eliminate_noops"):
            applied_flags[f] = bool(getattr(pc, f, False))
        out["pass_config_applied"] = applied_flags
        out["pass_config_requested"] = meta["pass_config_requested"]

        # Ground truth for the hand-written fused kernels.
        ops = {}
        for name in WATCH_OPS:
            if name not in op_registry:
                ops[name] = "not-registered"
                continue
            try:
                ops[name] = bool(cc.is_custom_op_enabled(name))
            except Exception as exc:                    # noqa: BLE001
                ops[name] = f"unknown: {exc}"
        out["custom_ops_enabled"] = ops

        # What the model actually got: RMSNorm instances are CustomOps whose
        # forward was bound at construction time.
        mm = cfg.model_config
        out["model"] = {
            "path": str(mm.model),
            "max_model_len": mm.max_model_len,
            "dtype": str(mm.dtype),
            "quantization": mm.quantization,
            "num_layers": getattr(getattr(mm.hf_config, "text_config", mm.hf_config),
                                  "num_hidden_layers", None),
        }

        # Reconcile: a flag counts as "applied" only if it is both resolved-true
        # and backed by a kernel that exists on this platform for this dtype.
        quant = mm.quantization
        fp8_paths = str(quant or "").lower()
        fp8_ok = ("fp8" in fp8_paths)
        out["reconciliation"] = {
            "fuse_norm_quant": {
                "requested": bool(meta["pass_config_requested"].get("fuse_norm_quant")),
                "resolved": applied_flags["fuse_norm_quant"],
                "exercised": bool(applied_flags["fuse_norm_quant"] and fp8_ok),
                "why_not": "" if fp8_ok else
                           "needs FP8 weights (fuse_norm_quant fuses norm->fp8 quant); "
                           f"this run serves dtype={mm.dtype}, quantization={quant}",
            },
            "fuse_act_quant": {
                "requested": bool(meta["pass_config_requested"].get("fuse_act_quant")),
                "resolved": applied_flags["fuse_act_quant"],
                "exercised": bool(applied_flags["fuse_act_quant"] and fp8_ok),
                "why_not": "" if fp8_ok else
                           "needs FP8 weights (patches silu_mul -> fp8 quant); "
                           f"this run serves dtype={mm.dtype}, quantization={quant}",
            },
            "enable_qk_norm_rope_fusion": {
                "requested": bool(meta["pass_config_requested"].get(
                    "enable_qk_norm_rope_fusion")),
                "resolved": applied_flags["enable_qk_norm_rope_fusion"],
                # Qwen2/Qwen2.5 has no QK-norm (that is Qwen3), so the pattern
                # has nothing to match. Recorded, not silently dropped.
                "exercised": False,
                "why_not": "Qwen2.5 has no Q/K RMSNorm to fuse (pattern is Qwen3-style)",
            },
            "fused_kernels": {
                "requested": meta["custom_ops"],
                "resolved": ops,
                "exercised": bool(ops.get("rms_norm") and ops.get("silu_and_mul")),
                "why_not": "" if (ops.get("rms_norm") and ops.get("silu_and_mul"))
                           else "custom fused kernels disabled for this arm",
            },
            "cudagraph": {
                "resolved": str(cc.cudagraph_mode),
                "exercised": str(cc.cudagraph_mode) != "NONE" and not cfg.model_config.enforce_eager,
            },
        }
        out["ok"] = True
    except Exception as exc:                            # noqa: BLE001
        out["ok"] = False
        out["error"] = f"{type(exc).__name__}: {exc}"
        out["traceback"] = traceback.format_exc()[-4000:]
        LOG.error("config probe failed: %s", out["error"])
    return out


def main() -> int:
    import os
    arm = os.environ["ARM"]
    out_dir = Path(os.environ.get("OUT_DIR", "/output"))
    doc = probe(arm)
    write_json_atomic(out_dir / "metrics" / f"fusion_flags_{arm}.json", doc)
    if doc.get("ok"):
        rec = doc["reconciliation"]
        LOG.info("arm=%s mode=%s cudagraph=%s kernels(rms=%s silu=%s)",
                 arm, doc["resolved"]["mode"], doc["resolved"]["cudagraph_mode"],
                 rec["fused_kernels"]["resolved"].get("rms_norm"),
                 rec["fused_kernels"]["resolved"].get("silu_and_mul"))
    return 0 if doc.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())