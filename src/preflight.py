#!/usr/bin/env python3
"""Verify the inputs are actually reachable from inside the pod, before any GPU
work starts.

Why a separate CPU Job instead of doing this at the top of the GPU arm: the GPU
node is the expensive thing (10.18 CNY/h), and the two ways the arm can die at
minute 3 are "a weight shard is missing" and "the lm-eval arrow cache is not
mounted". Both are detectable without a GPU. Failing here costs ~2 minutes on a
0.036 CNY/h pod instead of 10 minutes on a GPU pod plus a bet on whether the
retry finds a different problem.

This is not a substitute for the per-arm checks -- it is the cheap gate in front
of them.

The checks, and the failure each one prevents:

  * all 4 safetensors shards + index + tokenizer present and non-zero
    -> "model loading stops halfway through" on the GPU node
  * index.json shard list matches the files on disk
    -> a truncated upload that still has the right *filenames*
  * shard size sums to ~15 GB
    -> a shard that exists but is a 0-byte placeholder
  * each eval task's arrow cache directory exists
    -> lm-eval tries to reach huggingface.co and hangs on a pod with no egress
  * the output PVC is writable
    -> every metric write silently fails after a 70-minute run
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.config import (BENCH_PREFIX, EVAL_TASKS, MOUNT_BENCH_CACHE,  # noqa: E402
                          MOUNT_INPUT, MOUNT_OUTPUT, MODEL_BUCKET_PREFIX,
                          MODEL_DIR, MODEL_NAME)
from common.io_utils import Checklist, get_logger, write_json_atomic  # noqa: E402

LOG = get_logger("preflight")

# lm-eval task -> the arrow cache directory it needs, as it is laid out in
# benchmark_hf_cache/ds_cache. The hashes are lm-eval/datasets' own revision
# prefixes; matching on the dataset name alone would also match an incomplete
# `*.lock`-only directory.
# Layout on disk is <dataset>/<config>/<version>/*.arrow, e.g.
#   allenai___ai2_arc/ARC-Easy/0.0.0/210d0.../ai2_arc-test.arrow
# The config name matters: hellaswag lives under `default` and winogrande under
# `winogrande_xl`, so matching on the dataset dir alone cannot tell a complete
# cache from an empty one.
TASK_CACHE = {
    "arc_easy": "allenai___ai2_arc/ARC-Easy",
    "arc_challenge": "allenai___ai2_arc/ARC-Challenge",
    "hellaswag": "Rowan___hellaswag/default",
    "winogrande": "allenai___winogrande/winogrande_xl",
    "gsm8k": "openai___gsm8k/main",
}

MIN_TOTAL_BYTES = 14 * 1024 ** 3      # a full 7.6B bf16 is 15.24 GB
EXPECTED_SHARDS = 4


def check_model(ck: Checklist) -> dict:
    md = Path(MODEL_DIR)
    if not ck.check("model dir exists", md.is_dir(), str(md)):
        return {}
    index = md / "model.safetensors.index.json"
    ok_idx = ck.check("index json exists", index.is_file(),
                      f"{index.stat().st_size} B" if index.is_file() else "missing")
    shards = sorted(md.glob("model-*.safetensors"))
    ck.check(f"{EXPECTED_SHARDS} weight shards present",
             len(shards) == EXPECTED_SHARDS, f"found {len(shards)}")

    total = 0
    for s in shards:
        sz = s.stat().st_size
        total += sz
        ck.check(f"shard {s.name} non-trivial", sz > 1024 ** 3, f"{sz / 1e9:.2f} GB")
    ck.check("total weight bytes >= 14 GB", total >= MIN_TOTAL_BYTES,
             f"{total / 1e9:.2f} GB")

    if ok_idx:
        doc = json.loads(index.read_text())
        listed = sorted({v for v in doc.get("weight_map", {}).values()})
        ck.check("index shard list matches disk",
                 listed == [s.name for s in shards],
                 f"index={len(listed)} disk={len(shards)}")

    for f in ("config.json", "tokenizer.json", "tokenizer_config.json", "vocab.json"):
        p = md / f
        ck.check(f"{f} present", p.is_file() and p.stat().st_size > 0,
                 f"{p.stat().st_size} B" if p.is_file() else "missing")

    # The chat template lives inside tokenizer_config.json for Qwen; if it is
    # missing, every chat-formatted call fails at runtime instead of here.
    tc = md / "tokenizer_config.json"
    if tc.is_file():
        try:
            tcd = json.loads(tc.read_text())
            ck.check("chat_template present in tokenizer_config",
                     bool(tcd.get("chat_template")))
        except json.JSONDecodeError as exc:
            ck.check("tokenizer_config parses", False, str(exc))

    return {"total_bytes": total, "shards": [s.name for s in shards]}


def check_datasets(ck: Checklist) -> dict:
    root = Path(MOUNT_BENCH_CACHE)
    if not ck.check("bench cache dir exists", root.is_dir(), str(root)):
        return {}
    found = {}
    for task in EVAL_TASKS:
        rel = TASK_CACHE.get(task)
        if rel is None:
            ck.add(f"cache mapping for {task}", "skipped", "no mapping")
            continue
        d = root / rel
        # version dir + hash dir before the files: rglob, not glob.
        arrows = sorted(d.rglob("*.arrow"))
        has = d.is_dir() and bool(arrows)
        found[task] = {"dir": str(d), "arrows": [a.name for a in arrows]}
        ck.check(f"dataset cache for {task}", has,
                 f"{len(arrows)} arrow files" if has else f"missing under {d}")
    return found


def check_output(ck: Checklist) -> dict:
    out = Path(MOUNT_OUTPUT)
    info: dict = {"path": str(out)}
    if not ck.check("output dir exists", out.is_dir(), str(out)):
        return info
    probe = out / ".write_probe"
    try:
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        ck.check("output dir writable", True)
    except OSError as exc:
        ck.check("output dir writable", False, str(exc))
    try:
        st = os.statvfs(out)
        info["free_gb"] = round(st.f_bavail * st.f_frsize / 1e9, 2)
    except OSError:
        pass
    return info


def main() -> int:
    out_dir = Path(os.environ.get("OUT_DIR", "/output"))
    ck = Checklist("stage3-preflight",
                   out_dir / "checklists" / "preflight.json")
    LOG.info("preflight: model=%s bench=%s", MODEL_DIR, MOUNT_BENCH_CACHE)

    model = check_model(ck)
    ds = check_datasets(ck)
    outinfo = check_output(ck)

    doc = ck.dump()
    doc["details"] = {"model": model, "datasets": ds, "output": outinfo}
    write_json_atomic(out_dir / "checklists" / "preflight.json", doc)
    (out_dir / "checklists").mkdir(parents=True, exist_ok=True)
    (out_dir / "checklists" / "preflight.md").write_text(
        ck.render_markdown(), encoding="utf-8")

    if ck.passed:
        LOG.info("preflight PASSED (%d checks)", len(ck.items))
        return 0
    LOG.error("preflight FAILED:")
    for f in ck.failures():
        LOG.error("  - %s: %s", f["name"], f.get("detail", ""))
    return 1


if __name__ == "__main__":
    raise SystemExit(main())