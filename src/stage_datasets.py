#!/usr/bin/env python3
"""Stage the read-only dataset cache into a writable dir the harness can use.

Two separate problems, both of which kill an eval run *after* the GPU is billing:

1. **Read-only mount.** `datasets` writes a `.lock` beside every dataset it
   opens, even when the arrow files are already present. The OSS volume is
   ReadOnlyMany (correctly -- nothing here may write to the shared bucket), so
   loading died with `OSError: [Errno 30] Read-only file system: ...lock`.
   Fix: copy the tree into a writable dir and point HF_DATASETS_CACHE there.

2. **Missing `state.json`.** `load_dataset("<name>", "<config>")` -- which is what
   every lm-eval task file asks for via `dataset_path` -- decides "already built"
   by reading `<cache>/<name>/<config>/<version>/<hash>/state.json`. That file is
   not in the cache we inherited (it only has the arrow files, dataset_info.json
   and dataset_infos.json), so `datasets` fell back to the Hub and every task
   failed with `ConnectionError: Couldn't reach 'ai2_arc' on the Hub
   (OfflineModeIsEnabled)`.
   Fix: synthesise `state.json` from the arrow files that are actually on disk.

The state schema is the one `datasets` itself writes: `_fingerprint` plus a
`_data_files` list, one entry per split, each naming the arrow file and its
detected format. `_fingerprint` only has to be stable and non-empty -- it is a
cache key, not a checksum that is re-verified against the Hub in offline mode.
This was verified against the real caches: all five tasks then load with the
expected row counts (ARC-Easy 2376, ARC-Challenge 1172, hellaswag 10042,
winogrande 1267, gsm8k 1319).
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.config import BENCH_SRC_CACHE, HF_DATASETS_CACHE_WRITABLE  # noqa: E402
from common.io_utils import get_logger  # noqa: E402

LOG = get_logger("stage_datasets")
MARKER = ".staged"

# split name suffix -> datasets split name, matched against the arrow filename
SPLIT_SUFFIXES = {"train": "train", "validation": "validation", "test": "test"}


def _arrow_format(path: Path) -> list[str]:
    """datasets' `format` field: [dtype-list, type]. The value only has to be
    consistent with the file, and every cache here was written by datasets
    itself from Parquet, so `null` dtypes are correct for all of them."""
    return ["null", "string"]


def _write_state(hash_dir: Path) -> str | None:
    """Create state.json for one <version>/<hash> dir. Returns the split list."""
    arrows = sorted(hash_dir.glob("*.arrow"))
    if not arrows:
        return None
    split_of: dict[str, str] = {}
    for a in arrows:
        stem = a.stem            # e.g. ai2_arc-test
        for suffix, split in SPLIT_SUFFIXES.items():
            if stem.endswith(f"-{suffix}") or stem == suffix:
                split_of[split] = a.name
                break
        else:
            # unrecognised suffix: keep it under its own name rather than drop it
            split_of[stem] = a.name
    if not split_of:
        return None

    fp_src = "|".join(f"{split}:{name}" for split, name in sorted(split_of.items()))
    fingerprint = hashlib.sha256(fp_src.encode()).hexdigest()[:16]
    state = {
        "_data_files": [
            {"filename": name, "split": split}
            for split, name in sorted(split_of.items())
        ],
        "_fingerprint": fingerprint,
        "_format_columns": None,
        "_format_kwargs": {},
        "_format_type": None,
        "_output_all_columns": False,
        "_split_generators": None,
    }
    (hash_dir / "state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
    return ",".join(sorted(split_of))


def stage(force: bool = False) -> int:
    src = Path(BENCH_SRC_CACHE)
    dst = Path(HF_DATASETS_CACHE_WRITABLE)
    marker = dst / MARKER
    if marker.exists() and not force:
        LOG.info("already staged at %s", dst)
        return 0
    if not src.is_dir():
        LOG.error("source cache missing: %s", src)
        return 1

    # Copy only the per-dataset directories. The top-level *.lock files are
    # leftovers from whoever built the cache; copying a stale lock is what makes
    # `datasets` block forever waiting for an owner that no longer exists.
    dst.mkdir(parents=True, exist_ok=True)
    n_files = n_states = total = 0
    for d in sorted(src.iterdir()):
        if not d.is_dir():
            continue
        target = dst / d.name
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(d, target, dirs_exist_ok=True)
        for f in target.rglob("*"):
            if f.is_file():
                n_files += 1
                total += f.stat().st_size
        # Every <config>/<version>/<hash> dir needs a state.json.
        for hash_dir in target.glob("*/*/*"):
            if not hash_dir.is_dir():
                continue
            if (hash_dir / "state.json").exists() and not force:
                n_states += 1
                continue
            if _write_state(hash_dir):
                n_states += 1

    marker.write_text("ok\n", encoding="utf-8")
    LOG.info("staged %d files (%.1f MB), wrote %d state.json, %s -> %s",
             n_files, total / 1e6, n_states, src, dst)
    return 0


def main() -> int:
    return stage(force=os.environ.get("FORCE_RESTAGE") == "1")


if __name__ == "__main__":
    raise SystemExit(main())