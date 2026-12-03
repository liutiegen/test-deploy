#!/usr/bin/env python3
"""Emit local-dataset lm-eval task YAMLs that read the staged arrow files.

Why this is necessary rather than a workaround:

Every upstream lm-eval task declares `dataset_path: allenai/ai2_arc` and lets
`datasets` resolve it. That resolution asks the Hub for the dataset's revision
and fingerprint *before* it will accept a local cache, so with
`HF_DATASETS_OFFLINE=1` it fails no matter how complete the arrow cache is --
verified on the real node: copying the cache, and separately synthesising the
`state.json` the resolver looks for, both still ended in
`ConnectionError: Couldn't reach 'ai2_arc' on the Hub (OfflineModeIsEnabled)`.

What does work is what lm-eval itself supports: a task YAML whose
`dataset_path` is an arrow file on disk. `datasets` then reads it directly with
no Hub lookup, and every other field (doc_to_text, doc_to_target, metrics,
few-shot splits) is copied verbatim from the upstream definition, so the
measurement is the same one the upstream task would produce.

The upstream definitions are read out of the installed lm-eval package at
runtime -- not hard-coded here -- so a task definition change in lm-eval is not
silently ignored.

Mapping, verified against the real caches:
    arc_easy      ai2_arc/ARC-Easy        test   2376 rows
    arc_challenge ai2_arc/ARC-Challenge   test   1172 rows
    hellaswag     hellaswag/default       validation  10042 rows
    winogrande    winogrande/winogrande_xl validation  1267 rows
    gsm8k         gsm8k/main              test   1319 rows
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.config import (EVAL_TASKS, HF_DATASETS_CACHE_WRITABLE)  # noqa: E402
from common.io_utils import get_logger  # noqa: E402

LOG = get_logger("local_tasks")

OUT_DIR = Path(HF_DATASETS_CACHE_WRITABLE).parent / "lm_eval_local_tasks"

# lm-eval task -> (yaml filename in the lm-eval package, arrow dir, split).
# The yaml name is explicit because it is not always the task name: winogrande's
# definition lives in `default.yaml`, and using `<task>.yaml` silently found
# nothing.
TASK_ARROW = {
    "arc_easy": ("arc_easy.yaml", "allenai___ai2_arc/ARC-Easy", "test"),
    "arc_challenge": ("arc_challenge.yaml", "allenai___ai2_arc/ARC-Challenge", "test"),
    "hellaswag": ("hellaswag.yaml", "Rowan___hellaswag/default", "validation"),
    "winogrande": ("default.yaml", "allenai___winogrande/winogrande_xl", "validation"),
    "gsm8k": ("gsm8k.yaml", "openai___gsm8k/main", "test"),
}
WINONGRANDE_DIR = "winogrande"


def _find_arrow(rel: str, split: str) -> Path | None:
    base = Path(HF_DATASETS_CACHE_WRITABLE) / rel
    if not base.is_dir():
        return None
    for pat in (f"**/*-{split}.arrow", f"**/{split}*.arrow", f"**/*{split}*.arrow"):
        hits = sorted(base.glob(pat))
        if hits:
            return hits[0]
    return None


def _resolve_includes(text: str, task_dir: Path, depth: int = 0) -> str:
    """Flatten `include:` chains.

    Several upstream tasks are one-line subclasses: `arc_challenge.yaml` is
    `include: arc_easy.yaml` plus a `dataset_name`. Rewriting only the top file
    leaves no `dataset_path` in it at all, which is what made the first attempt
    die with KeyError: 'dataset_path'. Includes are merged parent-first so the
    child still overrides the parent.
    """
    if depth > 5:
        return text
    lines = text.splitlines()
    inc = [ln.split(":", 1)[1].strip() for ln in lines
           if ln.strip().startswith("include:")]
    own = [ln for ln in lines if not ln.strip().startswith("include:")]
    if not inc:
        return "\n".join(own)
    merged = ""
    for name in inc:
        parent = task_dir / name
        if not parent.exists():
            for cand in task_dir.parent.rglob(name):
                parent = cand
                break
        if parent.exists():
            merged += _resolve_includes(parent.read_text(encoding="utf-8"),
                                        parent.parent, depth + 1) + "\n"
    return merged + "\n".join(own)


def _upstream_yaml(task: str) -> tuple[str, Path] | None:
    """Read the installed lm-eval task definition, includes flattened, so every
    field other than dataset_path is preserved exactly."""
    spec = TASK_ARROW.get(task)
    if not spec:
        return None
    fname, _rel, _split = spec
    try:
        import lm_eval.tasks as _t
        root = Path(_t.__file__).resolve().parent
    except Exception:                               # noqa: BLE001
        return None
    for cand in root.rglob(fname):
        return _resolve_includes(cand.read_text(encoding="utf-8"), cand.parent), cand
    return None


def _rewrite(text: str, arrow_path: Path, task: str, src_yaml: Path) -> str:
    """Replace dataset_path/dataset_name with the local arrow file.

    `dataset_kwargs: {data_files: ...}` is what makes datasets read the file
    directly. The header comment is added so anyone opening the rendered YAML
    knows it is generated and which upstream task it mirrors.
    """
    lines = text.splitlines()
    out: list[str] = [
        "# GENERATED by src/local_tasks.py -- mirrors the upstream task definition,",
        f"# with dataset_path pointed at a local arrow file so no Hub call is made.",
        f"# upstream: {src_yaml}",
    ]
    for ln in lines:
        stripped = ln.strip()
        if stripped.startswith("dataset_path:"):
            out.append(f"dataset_path: {arrow_path}")
            continue
        if stripped.startswith("dataset_name:"):
            # a local arrow file has exactly one config; naming it would make
            # datasets look for a builder it cannot fetch
            continue
        out.append(ln)
    # data_files makes the read explicit: without it datasets still tries to
    # infer a builder from the path
    if not any(ln.strip().startswith("dataset_kwargs:") for ln in out):
        out.append(f"dataset_kwargs: {{data_files: {{'train': '{arrow_path}'}}}}")
    else:
        out = [ln for ln in out if not ln.strip().startswith("dataset_kwargs:")]
        out.append(f"dataset_kwargs: {{data_files: {{'train': '{arrow_path}'}}}}")
    return "\n".join(out) + "\n"


def build(tasks: list[str] | None = None) -> dict[str, str]:
    """Return {task: written_yaml_path or reason-for-failure}."""
    tasks = tasks or list(EVAL_TASKS)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    written: dict[str, str] = {}
    for t in tasks:
        spec = TASK_ARROW.get(t)
        if not spec:
            written[t] = "no arrow mapping"
            continue
        _fname, rel, split = spec
        arrow = _find_arrow(rel, split)
        if arrow is None:
            written[t] = f"arrow not found under {rel} for split {split}"
            continue
        up = _upstream_yaml(t)
        if up is None:
            written[t] = "upstream task yaml not found in lm-eval install"
            continue
        text, src_yaml = up
        dst = OUT_DIR / f"{t}.yaml"
        dst.write_text(_rewrite(text, arrow, t, src_yaml), encoding="utf-8")
        # `!function preprocess_winogrande.doc_to_text` resolves relative to the
        # yaml's own directory, so the helper module has to sit beside the copy.
        for helper in src_yaml.parent.glob("*.py"):
            shutil.copyfile(helper, OUT_DIR / helper.name)
        written[t] = str(dst)
        LOG.info("%s -> %s (%s)", t, arrow.name, dst)
    return written


def main() -> int:
    written = build()
    bad = {k: v for k, v in written.items() if not v.endswith(".yaml")}
    for k, v in written.items():
        LOG.info("%-14s %s", k, v)
    if bad:
        LOG.error("could not build local tasks for: %s", list(bad))
        return 1
    LOG.info("wrote %d local task definitions to %s", len(written), OUT_DIR)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())