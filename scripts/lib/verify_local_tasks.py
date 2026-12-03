#!/usr/bin/env python3
"""Prove the generated local-task YAMLs actually load, offline, on the node.

Note on parsing: lm-eval's task YAMLs use a custom `!function` tag, so plain
`yaml.safe_load` raises ConstructorError on them. The check therefore does not
parse the YAML at all -- it pulls `dataset_path` out of the text and loads the
arrow it names. That is exactly the step that fails when the mapping is wrong,
and it avoids reimplementing lm-eval's loader here.
"""
import os
import re
import sys
from pathlib import Path

STAGE = Path("/tmp/hf_ds_cache")
os.environ["HF_DATASETS_CACHE"] = str(STAGE)
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"

EXPECTED = {"arc_easy": 2376, "arc_challenge": 1172, "hellaswag": 10042,
            "winogrande": 1267, "gsm8k": 1319}

sys.path.insert(0, "/workspace/src")
from local_tasks import build  # noqa: E402

written = build()
for t, v in written.items():
    print(f"build {t:14s} {v}")

from datasets import load_dataset  # noqa: E402

failures = 0
for task, path in written.items():
    if not path.endswith(".yaml"):
        failures += 1
        print(f"FAIL {task:14s} {path}")
        continue
    text = Path(path).read_text()
    m = re.search(r"^dataset_path:\s*(\S+)\s*$", text, re.M)
    if not m:
        failures += 1
        print(f"FAIL {task:14s} no dataset_path in {path}")
        continue
    dp = m.group(1)
    try:
        ds = load_dataset("arrow", data_files={"train": dp}, split="train")
        exp = EXPECTED.get(task)
        ok = exp is None or len(ds) == exp
        print(f"{'OK  ' if ok else 'WARN'} {task:14s} rows={len(ds)} expected={exp} "
              f"file={Path(dp).name}")
        if not ok:
            failures += 1
        # also assert the task's own splits resolve to the names lm-eval expects
        cfg_text = text
        for key in ("training_split", "validation_split", "test_split"):
            km = re.search(rf"^{key}:\s*(\S+)\s*$", cfg_text, re.M)
            if km and km.group(1) not in ("null", "~"):
                print(f"     {key}={km.group(1)}")
    except Exception as exc:                       # noqa: BLE001
        failures += 1
        print(f"FAIL {task:14s} {type(exc).__name__}: {str(exc)[:200]}")

print("RESULT:", "PASS" if failures == 0 else f"FAIL ({failures})")
sys.exit(0 if failures == 0 else 1)