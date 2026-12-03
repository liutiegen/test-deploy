#!/usr/bin/env python3
"""Translate an experiment arm into a `vllm serve` command line.

The whole experiment hinges on this file: "fusion on" and "fusion off" are not
one flag, they are a matrix of four independent things, and conflating them is
how fusion benchmarks end up measuring nothing.

    dimension              eager          inductor          fused
    ---------------------  -------------  ----------------  ----------------
    vLLM fused kernels     all off        all off           all on
    torch.compile          NONE           VLLM_COMPILE      VLLM_COMPILE
    Inductor custom passes off            off               on (PassConfig)
    CUDA graphs            none           FULL_AND_PIECEWISE  same

Why the `inductor` arm exists: if only eager and fused are measured, the delta
contains both "vLLM's fused CUDA kernels" and "torch.compile's own fusion",
and a reader cannot tell which one produced the speedup. Three arms make the
attribution an actual measurement rather than a guess.

Caveat recorded honestly: `inductor` is not "fusion off with graphs on" in a
perfectly clean sense -- torch.compile always fuses what it can -- so it is
labelled `inductor` in the report, never `eager`.

The PassConfig FP8 flags (`fuse_norm_quant`, `fuse_act_quant`) are requested on
the fused arm even though they cannot apply to bf16 weights: they are part of
"the fusion set the vendor provides", the server logs whether they bound, and
the report records requested-vs-applied instead of claiming a win.
"""
from __future__ import annotations

import json
import shlex
from dataclasses import dataclass, field

from common.config import (ARM_LABELS, DTYPE, FUSION_FLAGS_REQUESTED,
                          GPU_MEMORY_UTILIZATION, MAX_MODEL_LEN, MODEL_DIR,
                          MODEL_NAME, SERVE_HOST, SERVE_PORT, TP_SIZE)


@dataclass
class ArmSpec:
    """One experimental condition, resolved down to the CLI flags it means."""
    name: str
    label: str
    enforce_eager: bool
    optimization_level: int | None
    custom_ops: str | None
    pass_config: dict = field(default_factory=dict)
    cudagraph_mode: str | None = None
    extra: dict = field(default_factory=dict)

    def compilation_config(self) -> dict:
        """Assemble the `--compilation-config` JSON for this arm.

        `enforce_eager` and `-cc.mode=none` overlap, but they are not the same
        knob in vLLM: enforce-eager additionally disables JIT kernel warmup.
        For a clean baseline both are used together, which is also what the
        vLLM docs call the "fusion off" configuration.
        """
        cc: dict = {}
        if self.custom_ops is not None:
            cc["custom_ops"] = [self.custom_ops]
        if self.pass_config:
            cc["pass_config"] = dict(self.pass_config)
        if self.cudagraph_mode is not None:
            cc["cudagraph_mode"] = self.cudagraph_mode
        cc.update(self.extra)
        return cc


def arm_spec(name: str) -> ArmSpec:
    if name == "eager":
        # Fully unoptimised reference: every op is its own kernel launch, the
        # RMSNorm+residual pair does two HBM round trips instead of one, and
        # SiLU+Mul is two kernels. -O0 stops vLLM from re-enabling compile.
        return ArmSpec(
            name="eager", label=ARM_LABELS["eager"],
            enforce_eager=True, optimization_level=0,
            custom_ops="none", cudagraph_mode="NONE",
        )
    if name == "inductor":
        # torch.compile on, vLLM fused kernels off. custom_ops=["none"] is what
        # makes RMSNorm fall back to forward_native, which Dynamo can then
        # fuse/decompose itself. Everything Inductor does is on; everything
        # hand-written is off.
        return ArmSpec(
            name="inductor", label=ARM_LABELS["inductor"],
            enforce_eager=False, optimization_level=2,
            custom_ops="none",
        )
    if name == "fused":
        # Everything on. `all` plus the explicit PassConfig set is the vendor's
        # own "max fusion" configuration at -O2.
        return ArmSpec(
            name="fused", label=ARM_LABELS["fused"],
            enforce_eager=False, optimization_level=2,
            custom_ops="all", pass_config=FUSION_FLAGS_REQUESTED,
        )
    raise ValueError(f"unknown arm: {name}")


def build_serve_cmd(arm: str, port: int = SERVE_PORT,
                    max_model_len: int = MAX_MODEL_LEN,
                    served_name: str = MODEL_NAME,
                    model_dir: str = MODEL_DIR) -> tuple[list[str], dict]:
    """Return (argv, metadata).

    argv is a list, never a shell string: the pass_config JSON contains spaces
    and nested quotes, and a shell string is exactly how that gets mangled.
    """
    spec = arm_spec(arm)
    argv = ["vllm", "serve", model_dir,
            "--served-model-name", served_name,
            "--host", SERVE_HOST, "--port", str(port),
            "--dtype", DTYPE,
            "--tensor-parallel-size", str(TP_SIZE),
            "--max-model-len", str(max_model_len),
            "--gpu-memory-utilization", str(GPU_MEMORY_UTILIZATION),
            "--trust-remote-code",
            "--disable-log-requests"]

    if spec.enforce_eager:
        argv.append("--enforce-eager")
    if spec.optimization_level is not None:
        argv += ["--optimization-level", str(spec.optimization_level)]

    cc = spec.compilation_config()
    if cc:
        argv += ["--compilation-config", json.dumps(cc, separators=(",", ":"))]

    meta = {
        "arm": spec.name,
        "label": spec.label,
        "enforce_eager": spec.enforce_eager,
        "optimization_level": spec.optimization_level,
        "custom_ops": spec.custom_ops,
        "compilation_config": cc,
        "pass_config_requested": spec.pass_config,
        "command": " ".join(shlex.quote(a) for a in argv),
    }
    return argv, meta


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description="print a vllm serve command for an arm")
    ap.add_argument("arm", choices=["eager", "inductor", "fused"])
    ap.add_argument("--port", type=int, default=SERVE_PORT)
    ap.add_argument("--max-model-len", type=int, default=MAX_MODEL_LEN)
    ap.add_argument("--json", action="store_true", help="print metadata as JSON")
    a = ap.parse_args()
    argv, meta = build_serve_cmd(a.arm, a.port, a.max_model_len)
    print(json.dumps(meta, indent=2) if a.json else meta["command"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())