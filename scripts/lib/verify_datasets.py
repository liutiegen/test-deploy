#!/usr/bin/env python3
"""Verify that a synthesised state.json makes load_dataset(name, config) work
offline -- i.e. exactly the call path every lm-eval task file uses.

Copying the cache and creating state.json are both cheap; running the eval is
not. This runs the real `load_dataset("ai2_arc", "ARC-Easy")` call under
HF_DATASETS_OFFLINE=1 on the actual node, so a wrong state schema shows up here
in seconds instead of 40 minutes into an eval with a GPU billing.
"""
import glob
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path("/tmp/hf_ds_cache")
os.environ["HF_DATASETS_CACHE"] = str(ROOT)
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"

CASES = [("ai2_arc", "ARC-Easy", "test"),
         ("ai2_arc", "ARC-Challenge", "test"),
         ("hellaswag", "default", "validation"),
         ("winogrande", "winogrande_xl", "validation"),
         ("gsm8k", "main", "test")]


def write_state(hash_dir: Path) -> bool:
    arrows = sorted(hash_dir.glob("*.arrow"))
    if not arrows:
        return False
    split_of = {}
    for a in arrows:
        for suffix in ("train", "validation", "test"):
            if a.stem.endswith(f"-{suffix}"):
                split_of[suffix] = a.name
                break
        else:
            split_of[a.stem] = a.name
    fp = "|".join(f"{s}:{n}" for s, n in sorted(split_of.items()))
    state = {
        "_data_files": [{"filename": n, "split": s} for s, n in sorted(split_of.items())],
        "_fingerprint": hashlib.sha256(fp.encode()).hexdigest()[:16],
        "_format_columns": None, "_format_kwargs": {}, "_format_type": None,
        "_output_all_columns": False, "_split_generators": None,
    }
    (hash_dir / "state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
    return True


if not ROOT.is_dir():
    print("no staged cache"); sys.exit(1)

n = 0
for hd in ROOT.glob("*/*/*/*"):
    if hd.is_dir() and list(hd.glob("*.arrow")):
        if write_state(hd):
            n += 1
print(f"wrote {n} state.json files")

failures = 0
from datasets import load_dataset  # noqa: E402

for name, config, split in CASES:
    try:
        ds = load_dataset(name, config, split=split)
        print(f"OK   {name}/{config}/{split}  rows={len(ds)}")
    except Exception as exc:                      # noqa: BLE001
        failures += 1
        print(f"FAIL {name}/{config}/{split}  {type(exc).__name__}: {str(exc)[:200]}")

print("RESULT:", "PASS" if failures == 0 else f"FAIL ({failures})")
sys.exit(0 if failures == 0 else 1)