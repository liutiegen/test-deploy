#!/usr/bin/env python3
"""Structured logging and safe file writes shared by every stage.

Two things this exists to prevent:

1. A run that "succeeded" with no usable log. Every stage writes JSONL to
   `logs/` (local) and mirrors to the bucket, so a failed pod's evidence
   survives its own death.
2. Half-written result files. Metrics are written to `<path>.tmp` then renamed,
   because a pod killed mid-eval otherwise leaves a valid-looking JSON that
   parses into the wrong numbers.
"""
from __future__ import annotations

import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Iterable


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    log = logging.getLogger(name)
    if log.handlers:
        return log
    log.setLevel(level)
    fmt = logging.Formatter(
        "%(asctime)s %(levelname)-5s [%(name)s] %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    log.addHandler(sh)
    path = os.environ.get("LOG_FILE")
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(path)
        fh.setFormatter(fmt)
        log.addHandler(fh)
    log.propagate = False
    return log


def write_json_atomic(path: str | Path, obj: Any, indent: int = 2) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=indent, ensure_ascii=False, default=str)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, p)


def append_jsonl(path: str | Path, record: dict) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    record = {"ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **record}
    with open(p, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def read_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


class Checklist:
    """A named list of pass/fail checks that is always persisted.

    Every stage ends by writing its checklist, including when it fails: the
    point of the checklist is the record of what was verified, so a checklist
    that only exists on success is worthless.
    """

    def __init__(self, stage: str, path: str | Path | None = None):
        self.stage = stage
        self.items: list[dict] = []
        self.path = Path(path) if path else None

    def check(self, name: str, ok: bool, detail: str = "") -> bool:
        self.items.append({"name": name, "ok": bool(ok), "detail": str(detail)})
        return bool(ok)

    def add(self, name: str, status: str, detail: str = "") -> None:
        self.items.append({"name": name, "status": status, "detail": str(detail)})

    @property
    def passed(self) -> bool:
        return all(i.get("ok", True) for i in self.items)

    def failures(self) -> Iterable[dict]:
        return [i for i in self.items if not i.get("ok", True)]

    def dump(self) -> dict:
        doc = {"stage": self.stage,
               "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "passed": self.passed,
               "n_items": len(self.items),
               "n_failed": len(self.failures()),
               "items": self.items}
        if self.path:
            write_json_atomic(self.path, doc)
        return doc

    def render_markdown(self) -> str:
        lines = [f"# Checklist - {self.stage}", "",
                 f"generated: {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}",
                 f"result: {'PASS' if self.passed else 'FAIL'}"
                 f" ({len(self.items) - len(self.failures())}/{len(self.items)})", "",
                 "| # | check | result | detail |", "|---|---|---|---|"]
        for n, it in enumerate(self.items, 1):
            if "ok" in it:
                mark = "PASS" if it["ok"] else "**FAIL**"
            else:
                mark = it.get("status", "")
            detail = str(it.get("detail", "")).replace("|", "\\|")[:200]
            lines.append(f"| {n} | {it['name']} | {mark} | {detail} |")
        return "\n".join(lines) + "\n"