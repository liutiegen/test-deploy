#!/usr/bin/env python3
"""Rewrite already-generated local task YAMLs to register every split.

Used for on-node verification only: it patches the files `local_tasks.build`
wrote in a previous (buggy) revision so the corrected data_files shape can be
tested against a live server without rebuilding the image.

Why every split: lm-eval reads `training_split` for few-shot examples before it
scores anything, so a data_files dict that only names the eval split raises
KeyError: 'train' -- which is exactly what happened.
"""
import re
import sys
from pathlib import Path

OUT = Path("/tmp/lm_eval_local_tasks")

for f in sorted(OUT.glob("*.yaml")):
    txt = f.read_text()
    hits = re.findall(r"'([^']+\.arrow)'", txt)
    if not hits:
        continue
    arrow_dir = Path(hits[0]).parent
    files = {}
    for a in sorted(arrow_dir.glob("*.arrow")):
        for s in ("train", "validation", "test"):
            if a.stem.endswith(f"-{s}"):
                files[s] = str(a)
                break
    keep = [ln for ln in txt.splitlines()
            if not ln.startswith("dataset_path:") and not ln.startswith("dataset_kwargs:")]
    keep.append("dataset_path: arrow")
    ents = ", ".join(f"'{k}': '{v}'" for k, v in sorted(files.items()))
    keep.append("dataset_kwargs: {data_files: {" + ents + "}}")
    f.write_text("\n".join(keep) + "\n")
    print(f"patched {f.name}: {sorted(files)}")
print("done")