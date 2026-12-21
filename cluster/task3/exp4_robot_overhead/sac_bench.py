#!/usr/bin/env python3
"""Exp4 SAC benchmark server: the task2 robot learner
(online_sac_worker.OnlineSACRobot, imported unchanged) behind a JSON-lines TCP
port, so the driver can time training windows while it changes what the
co-located DHT peer does. A step is one collect_and_train(1) call: one env
step plus UPDATES_PER_STEP SAC updates, exactly as in a robot's FL round.

  {"cmd": "info"}             -> pid, CPU affinity, torch threads, buffer size
  {"cmd": "run", "steps": S}  -> per-step ms, wall and process CPU seconds
  {"cmd": "quit"}

Runs in robot.sif with PYTHONPATH=/pylibs2:/pylibs:/cluster_app/task2/worker."""
from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import sys
import threading
import time


def lifetime_guard(max_lifetime: float) -> None:
    """Exit if the launcher goes away or after max_lifetime seconds."""
    parent, t_end = os.getppid(), time.time() + max_lifetime

    def watch() -> None:
        while os.getppid() == parent and time.time() < t_end:
            time.sleep(2.0)
        os._exit(0)

    threading.Thread(target=watch, daemon=True).start()


def run_window(robot, steps: int) -> dict:
    """Times `steps` steps back to back; t0 (wall clock) lets the driver put
    every step on the run's timeline (step i ends t0 + sum(ms[:i+1]))."""
    ms = []
    start = time.time()
    c0, t0 = time.process_time(), time.perf_counter()
    for _ in range(steps):
        s = time.perf_counter()
        robot.collect_and_train(1)
        ms.append(round((time.perf_counter() - s) * 1000.0, 4))
    return {"ok": 1, "ms": ms, "t0": start, "wall_s": time.perf_counter() - t0,
            "cpu_s": time.process_time() - c0, "buffer": len(robot.replay)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--bind", default="127.0.0.1")
    p.add_argument("--warmup-steps", type=int, default=1000)
    p.add_argument("--max-lifetime", type=float, default=5400.0)
    a = p.parse_args()
    lifetime_guard(a.max_lifetime)

    sys.path.insert(0, os.environ.get("TASK2_WORKER_DIR", "/cluster_app/task2/worker"))
    import torch
    import online_sac_worker as osw               # task2 worker, unchanged
    # The worker turns SIGTERM/SIGINT into a "finish the FL round" flag; this
    # process has no FL round, so let the signals stop it.
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    signal.signal(signal.SIGINT, signal.SIG_DFL)

    t = time.perf_counter()
    robot = osw.OnlineSACRobot(0)
    robot.collect_and_train(osw.MIN_BUFFER_FILL)  # random-action fill
    robot.collect_and_train(a.warmup_steps)       # SAC updates from here on
    try:
        affinity = sorted(os.sched_getaffinity(0))
    except AttributeError:                       # not Linux (local test)
        affinity = []
    info = {"ok": 1, "pid": os.getpid(), "affinity": affinity,
            "torch_threads": torch.get_num_threads(),
            "omp_threads": os.environ.get("OMP_NUM_THREADS", ""),
            "env": osw.ENV_NAME, "batch": osw.BATCH_SIZE,
            "updates_per_step": osw.UPDATES_PER_STEP,
            "buffer": len(robot.replay),
            "setup_s": round(time.perf_counter() - t, 1)}
    print(f"sac_bench ready: {json.dumps(info)}", flush=True)

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((a.bind, a.port))
    srv.listen(1)
    print(f"sac_bench listening on {a.bind}:{a.port}", flush=True)
    while True:
        conn, _ = srv.accept()
        f = conn.makefile("rwb")
        for line in f:
            req = json.loads(line)
            cmd = req.get("cmd")
            if cmd == "info":
                resp = dict(info, buffer=len(robot.replay))
            elif cmd == "run":
                resp = run_window(robot, int(req["steps"]))
            elif cmd == "quit":
                f.write(b'{"ok": 1}\n')
                f.flush()
                return
            else:
                resp = {"ok": 0, "error": f"unknown cmd {cmd!r}"}
            f.write((json.dumps(resp) + "\n").encode())
            f.flush()
        conn.close()


if __name__ == "__main__":
    main()
