#!/usr/bin/env python3
"""No-GPU self test. Runs on the ACR build machine, where there is no card.

What it can prove without a GPU, and why these checks are worth their cost:

  * every module imports -- a syntax/indirection error caught here is caught
    before a GPU node is billing, which is the entire point;
  * the three arms resolve to three *distinct* configurations -- the most
    likely silent failure of this project is two arms that quietly compile to
    the same flags, producing a beautiful "0% difference" report;
  * each arm's fusion set is what its label claims -- "eager must not have
    custom ops" is asserted, not assumed;
  * the CLI assembly survives JSON round-trip -- the pass_config dict is
    embedded in argv, and a quoting bug there shows up as a server that starts
    with defaults, which is indistinguishable from "fusion made no difference".

It must not touch CUDA: the build host has no driver, and an import-time
`torch.cuda.is_available()` on some vLLM paths is enough to abort the build.
"""
from __future__ import annotations

import json
import shlex
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.config import ARMS, FUSION_FLAGS_REQUESTED  # noqa: E402


def main() -> int:
    failures: list[str] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
        if not ok:
            failures.append(name)

    # 1) imports
    for mod in ("common.config", "common.io_utils", "serve.arms",
                "serve.probe_config", "eval.evaluate", "bench.bench_arm",
                "report.summarize", "preflight", "run_arm", "stage_datasets",
                "local_tasks"):
        try:
            __import__(mod)
            check(f"import {mod}", True)
        except Exception as exc:                        # noqa: BLE001
            check(f"import {mod}", False, f"{type(exc).__name__}: {exc}")

    from serve.arms import arm_spec, build_serve_cmd

    # 2) three arms, three distinct configurations
    sigs = {}
    for a in ARMS:
        argv, meta = build_serve_cmd(a)
        sigs[a] = (meta["enforce_eager"], meta["optimization_level"],
                   meta["custom_ops"], json.dumps(meta["compilation_config"],
                                                  sort_keys=True))
        check(f"arm {a}: argv is a list", isinstance(argv, list))
        check(f"arm {a}: argv[0:2] == vllm serve", argv[:2] == ["vllm", "serve"])
        # Round-trip the embedded JSON exactly as a shell would hand it over.
        if "--compilation-config" in argv:
            i = argv.index("--compilation-config")
            parsed = json.loads(argv[i + 1])
            check(f"arm {a}: compilation-config round-trips",
                  isinstance(parsed, dict), str(parsed)[:120])
    check("three arms are pairwise distinct", len(set(sigs.values())) == len(ARMS),
          f"{len(set(sigs.values()))} distinct of {len(ARMS)}")

    # 3) the fusion claim of each arm
    e = arm_spec("eager")
    check("eager: custom ops disabled", e.custom_ops == "none", str(e.custom_ops))
    check("eager: enforce_eager set", e.enforce_eager)
    check("eager: -O0", e.optimization_level == 0)
    check("eager: no pass_config requested", not e.pass_config,
          str(e.pass_config))

    i = arm_spec("inductor")
    check("inductor: custom ops disabled", i.custom_ops == "none")
    check("inductor: compile enabled (-O2)", i.optimization_level == 2)
    check("inductor: no pass_config", not i.pass_config)

    f = arm_spec("fused")
    check("fused: custom ops enabled", f.custom_ops == "all")
    check("fused: -O2", f.optimization_level == 2)
    check("fused: pass_config carries the fusion set",
          f.pass_config == FUSION_FLAGS_REQUESTED,
          str(sorted(f.pass_config)))
    check("fused: norm/act quant fusion requested",
          f.pass_config.get("fuse_norm_quant") and f.pass_config.get("fuse_act_quant"))

    # 4) the eager arm must not smuggle compile in through compilation_config
    argv_e, _ = build_serve_cmd("eager")
    if "--compilation-config" in argv_e:
        cc = json.loads(argv_e[argv_e.index("--compilation-config") + 1])
        check("eager: cudagraph_mode NONE", cc.get("cudagraph_mode") == "NONE", str(cc))
        check("eager: custom_ops none via cc", cc.get("custom_ops") == ["none"], str(cc))

    # 5) no CLI may be handed a bare HF model id: the pods have no egress, and a
    #    bare id reaches the network in three different places (AsyncEngineArgs.
    #    get_model_path, lm-eval's tokenizer resolution, and the bench client's
    #    prompt tokenizer). Every one of those failed on the real node.
    import inspect as _i
    from bench import bench_arm as _b
    src_b = _i.getsource(_b.one_run)
    check("bench passes a local --tokenizer",
          '"--tokenizer"' in src_b and "MODEL_DIR" in src_b,
          "missing tokenizer path -> bench calls huggingface.co")
    from serve import arms as _a
    _argv, _ = _a.build_serve_cmd("eager")
    check("serve positional model is an absolute path",
          _argv[2].startswith("/"), _argv[2])

    # 6) lm-eval must group by few-shot count: --num_fewshot is a global int.
    from eval import evaluate as _e
    src_e = _i.getsource(_e.run_lm_eval)
    # --num_fewshot is a global int, so it must be passed once per invocation;
    # invocations are now per task because each task's helper modules collide by
    # name. Assert the property that actually prevents the argparse error: the
    # value handed to --num_fewshot is looked up, never a task name.
    check("lm-eval passes num_fewshot as an int", 'str(shots)' in src_e,
          "per-task --num_fewshot makes argparse read the task name as an int")
    check("lm-eval includes a per-task path", "--include_path" in src_e and "task_dir" in src_e,
          "helper modules collide across tasks; each needs its own dir")
    check("lm-eval merges every results file",
          "find_results" in _i.getsource(_e.evaluate_arm))

    # 7) the eval must use generated local task defs, never the Hub path
    src_ev = _i.getsource(_e.run_lm_eval)
    check("eval passes --include_path for local tasks",
          "--include_path" in src_ev and "local_tasks" in src_ev,
          "upstream tasks resolve datasets via the Hub, which the pods cannot reach")
    from common.config import HF_DATASETS_CACHE_WRITABLE
    check("HF datasets cache is writable, not the RO mount",
          not HF_DATASETS_CACHE_WRITABLE.startswith("/bench_cache"), 
          HF_DATASETS_CACHE_WRITABLE)

    # 8) nothing may reference a path that is not mounted
    for a in ARMS:
        argv, meta = build_serve_cmd(a)
        model_arg = argv[2]
        check(f"arm {a}: model path under /data", model_arg.startswith("/data/"),
              model_arg)

    # 6) shell round-trip: the command string must re-parse to the same argv
    for a in ARMS:
        argv, meta = build_serve_cmd(a)
        check(f"arm {a}: command string re-parses identically",
              shlex.split(meta["command"]) == argv)

    print()
    if failures:
        print(f"SELFTEST FAILED ({len(failures)}): {failures}")
        return 1
    print("SELFTEST PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())