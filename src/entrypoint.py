#!/usr/bin/env python3
"""Single container entrypoint, dispatched by MODE.

One image, one entrypoint, seven modes. Why not seven images: the arms must be
compared on an identical Python/torch/vLLM stack, and seven Dockerfiles is seven
chances for those stacks to diverge silently. The mode also keeps the k8s Job
spec nearly identical across steps, so a manifest diff only shows what changed.

    MODE=preflight     input verification, no GPU
    MODE=run_arm       one arm end to end: probe -> serve -> eval -> bench
    MODE=probe         only introspect the resolved VllmConfig
    MODE=evaluate      only lm-eval against a running endpoint
    MODE=bench         only vllm bench serve
    MODE=summarize     fold all arms into the report
    MODE=selftest      import + unit checks, no GPU (runs on the build host)

Everything writes under OUT_DIR (/output, the mounted bucket); nothing writes to
/data, which is mounted read-only for a reason.
"""
from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))

MODES = {
    "preflight": "preflight",
    "run_arm": "run_arm",
    "probe": "serve.probe_config",
    "evaluate": "eval.evaluate",
    "bench": "bench.bench_arm",
    "summarize": "report.summarize",
    "selftest": "selftest",
}


def main(argv: list[str]) -> int:
    mode = os.environ.get("MODE") or (argv[1] if len(argv) > 1 else "")
    if mode not in MODES:
        print(f"MODE must be one of {sorted(MODES)}; got {mode!r}", file=sys.stderr)
        return 2
    mod = importlib.import_module(MODES[mode])
    if not hasattr(mod, "main"):
        print(f"module {MODES[mode]} has no main()", file=sys.stderr)
        return 2
    return int(mod.main() or 0)


if __name__ == "__main__":
    sys.exit(main(sys.argv))