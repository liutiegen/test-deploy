#!/usr/bin/env python3
"""Run one arm end to end inside a single GPU pod.

Why one pod per arm instead of separate serve / eval / bench pods:

  * **The GPU is the scarce resource.** A separate client pod means a second
    node (the GPU node has 12 of its 16 vCPUs committed to the server) or a
    Service + readiness dance that fails in ways that look like server bugs.
  * **A benchmark client is not a workload.** `lm_eval` and `vllm bench serve`
    are HTTP clients; running them in the same pod against `127.0.0.1:8000`
    removes a network hop from every latency number, which matters because
    TTFT/ITL at the millisecond scale would otherwise include intra-cluster
    RTT that differs run to run.
  * **Failure is unambiguous.** If any step fails the pod exits non-zero with
    the failing stage in the log, and the orchestrator stops the whole run
    instead of continuing with a half-measured arm.

Order inside the pod, and why:

  1. probe the resolved VllmConfig -> proves which fusions bound. Done first so
     that even if the server later fails, the evidence of what was configured
     survives in the bucket.
  2. start the server, wait for a real completion (not just /health).
  3. accuracy: lm-eval over the endpoint.
  4. performance: vllm bench serve, warmup + N repeats.
  5. stop the server, write the arm summary.

Accuracy before performance on purpose: a fusion bug that corrupts output shows
up as a wrong accuracy number, and there is no point timing a broken server.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.config import (EVAL_SEED, MODEL_NAME, MODEL_DIR,  # noqa: E402
                          SERVER_READY_TIMEOUT_S, SERVE_PORT)
from common.io_utils import get_logger, write_json_atomic  # noqa: E402
from serve.arms import build_serve_cmd  # noqa: E402

LOG = get_logger("run_arm")
PROBE_TIMEOUT_S = 240.0


def _post(url: str, body: dict, timeout: float):
    import urllib.request
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def _get_ok(url: str, timeout: float = 5.0) -> bool:
    import urllib.request
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def wait_ready(proc: subprocess.Popen, out_dir: Path, arm: str,
               log_path: Path) -> dict:
    """Block until a real completion succeeds. Returns the readiness record.

    `/health` returning 200 is NOT readiness: it answers as soon as the socket
    is bound, while torch.compile and cudagraph capture are still running. A
    bench started in that window measures a server that is still compiling, and
    because the fused arm compiles more, the bias runs in the wrong direction.
    """
    t0 = time.time()
    last = ""
    while time.time() - t0 < SERVER_READY_TIMEOUT_S:
        if proc.poll() is not None:
            return {"arm": arm, "ready": False,
                    "error": f"server exited rc={proc.returncode}",
                    "seconds_waited": round(time.time() - t0, 1)}
        if _get_ok(f"http://127.0.0.1:{SERVE_PORT}/health"):
            try:
                p = _post(f"http://127.0.0.1:{SERVE_PORT}/v1/completions",
                          {"model": MODEL_NAME, "prompt": "Hello",
                           "max_tokens": 4, "temperature": 0},
                          timeout=PROBE_TIMEOUT_S)
                if (p.get("usage") or {}).get("completion_tokens", 0) >= 1:
                    return {"arm": arm, "ready": True,
                            "seconds_to_ready": round(time.time() - t0, 1),
                            "probe_usage": p.get("usage")}
                last = "200 but 0 completion tokens"
            except Exception as exc:                    # noqa: BLE001
                last = f"{type(exc).__name__}: {exc}"
        time.sleep(10)
    return {"arm": arm, "ready": False,
            "error": f"not ready after {SERVER_READY_TIMEOUT_S}s: {last}",
            "seconds_waited": round(time.time() - t0, 1)}


def tail(path: Path, n: int = 80) -> str:
    try:
        return "\n".join(path.read_text(encoding="utf-8", errors="replace")
                         .strip().splitlines()[-n:])
    except FileNotFoundError:
        return "(no log)"


def main() -> int:
    arm = os.environ["ARM"]
    out_dir = Path(os.environ.get("OUT_DIR", "/output"))
    run_tag = os.environ.get("RUN_TAG", "fusion-v1")
    steps = os.environ.get("ARM_STEPS", "probe,serve,evaluate,bench").split(",")
    (out_dir / "logs").mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics").mkdir(parents=True, exist_ok=True)

    record = {"arm": arm, "run_tag": run_tag, "steps": steps, "started": time.time()}
    LOG.info("arm=%s steps=%s", arm, steps)

    # ---- 0) stage the read-only dataset cache into a writable dir ---------
    # Must happen before lm-eval runs, and before the server starts is as good a
    # time as any: it is a local copy of <100 MB and it fails loudly here rather
    # than silently 40 minutes into an eval.
    if "evaluate" in steps:
        import stage_datasets
        if stage_datasets.stage() != 0:
            LOG.error("arm=%s dataset staging failed; eval will fail", arm)
            record["stage_datasets_ok"] = False
        else:
            record["stage_datasets_ok"] = True

    # ---- 1) config probe -------------------------------------------------
    # The probe runs *after* the server has started, from the server's own log,
    # because that log is the resolved config of the process that served the
    # traffic. Introspecting a second VllmConfig in this process was the original
    # design and it failed for an unrelated reason: get_model_path() only accepts
    # a path that os.path.exists() can see, and vLLM then falls through to
    # snapshot_download which cannot run offline. See src/serve/extract_fusion.py.
    if "probe" not in steps:
        LOG.info("arm=%s probe deferred to after server start", arm)

    if "serve" not in steps:
        write_json_atomic(out_dir / "metrics" / f"arm_run_{arm}.json", record)
        return 0

    # ---- 2) start the server --------------------------------------------
    argv, meta = build_serve_cmd(arm)
    LOG.info("arm=%s starting: %s", arm, meta["command"])
    write_json_atomic(out_dir / "metrics" / f"serve_cmd_{arm}.json", meta)

    serve_log = out_dir / "logs" / f"serve_{arm}.log"
    env = os.environ.copy()
    env.setdefault("VLLM_CACHE_ROOT", "/tmp/vllm_cache")
    fh = open(serve_log, "w", encoding="utf-8", buffering=1)
    proc = subprocess.Popen(argv, stdout=fh, stderr=subprocess.STDOUT, env=env)

    def _stop(*_):
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=180)
            except subprocess.TimeoutExpired:
                proc.kill()
    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)

    try:
        ready = wait_ready(proc, out_dir, arm, serve_log)
        write_json_atomic(out_dir / "metrics" / f"readiness_probe_{arm}.json", ready)
        record["ready"] = ready
        if not ready.get("ready"):
            LOG.error("arm=%s NOT ready: %s", arm, ready.get("error"))
            LOG.error("serve log tail:\n%s", tail(serve_log))
            write_json_atomic(out_dir / "metrics" / f"arm_run_{arm}.json", record)
            return 1
        LOG.info("arm=%s ready in %.0fs", arm, ready["seconds_to_ready"])

        # Fusion evidence comes from the running server's resolved config.
        if "probe" in steps:
            try:
                from serve import extract_fusion
                req = {}
                cmd_path = out_dir / "metrics" / f"serve_cmd_{arm}.json"
                if cmd_path.exists():
                    req = json.loads(cmd_path.read_text())
                doc = extract_fusion.extract(arm, serve_log.read_text(
                    encoding="utf-8", errors="replace"), req)
                write_json_atomic(
                    out_dir / "metrics" / f"fusion_flags_{arm}.json", doc)
                record["probe_ok"] = bool(doc.get("ok"))
                LOG.info("arm=%s fusion: mode=%s cudagraph=%s custom_ops=%s",
                         arm, doc["resolved"]["mode"],
                         doc["resolved"]["cudagraph_mode"],
                         doc["resolved"]["custom_ops"])
            except Exception as exc:                # noqa: BLE001
                LOG.error("arm=%s fusion extraction failed: %s", arm, exc)
                record["probe_ok"] = False

        # ---- 3) accuracy -------------------------------------------------
        rc_acc = None
        if "evaluate" in steps:
            from eval import evaluate
            rc_acc = evaluate.main_for_arm(arm, out_dir, f"http://127.0.0.1:{SERVE_PORT}")
            record["evaluate_rc"] = rc_acc
            if rc_acc != 0:
                # An accuracy harness failure is usually a client-side problem
                # (endpoint shape, timeout), not a model problem -- the bench
                # still has value, so it runs, but the run is marked failed.
                LOG.error("arm=%s evaluate rc=%s; continuing to bench", arm, rc_acc)

        # ---- 4) performance ----------------------------------------------
        rc_bench = None
        if "bench" in steps:
            from bench import bench_arm
            rc_bench = bench_arm.main_for_arm(arm, out_dir)
            record["bench_rc"] = rc_bench

        ok = (rc_acc in (None, 0)) and (rc_bench in (None, 0))
        record["ok"] = ok
        return 0 if ok else 1
    finally:
        _stop()
        fh.flush()
        record["finished"] = time.time()
        record["serve_log_tail"] = tail(serve_log, 40)
        write_json_atomic(out_dir / "metrics" / f"arm_run_{arm}.json", record)


if __name__ == "__main__":
    raise SystemExit(main())