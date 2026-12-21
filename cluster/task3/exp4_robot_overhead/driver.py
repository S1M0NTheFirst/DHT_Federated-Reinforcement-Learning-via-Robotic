#!/usr/bin/env python3
"""Exp4 driver: runtime overhead of the overlay on a robot.

The robot = the task2 SAC learner (sac_bench.py) and the robot's own DHT peer,
pinned to the same CPUs; the rest of the ring runs on other nodes. The driver
(on its own CPU) times EXP4 training windows of the learner while the peer is
  none : suspended (SIGSTOP), so the overlay does nothing on the robot's CPUs
  idle : running, no DHT operations (a robot's steady state)
  rate : publishing and looking up records at --rate ops/s
  max  : publishing and looking up back to back (upper bound)
Every repeat runs each condition once, order rotated per repeat. Appends one
row per window to exp4_windows.csv, every step (time and when it ended) to
exp4_steps.csv, and a 1 s sample of the learner's and the peer's CPU and
memory to exp4_timeline.csv (times in s from the first window's setup)."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import signal
import statistics as st
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "exp3_overlay_scale"))
from bench import ProcConn  # noqa: E402

WINDOW_FIELDS = ["repeat", "slot", "condition", "steps", "wall_s", "steps_per_s",
                 "p50_ms", "p95_ms", "p99_ms", "max_ms", "sac_cpu_s",
                 "peer_cpu_s", "peer_tx_msgs", "peer_rx_msgs", "peer_tx_bytes",
                 "peer_rx_bytes", "dht_ops", "dht_failed", "dht_op_med_ms",
                 "dht_ops_per_s", "peer_rss_mb", "sac_rss_mb", "t_start_s",
                 "t_end_s"]
STEP_FIELDS = ["repeat", "condition", "step", "ms", "t_s"]
TIMELINE_FIELDS = ["t_s", "condition", "sac_cpu_pct", "peer_cpu_pct",
                   "sac_rss_mb", "peer_rss_mb"]
CLK_TCK = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100
WARMUP_PAIRS = 20


def quantile(xs: list[float], q: float) -> float:
    s = sorted(xs)
    return s[min(len(s) - 1, int(q * len(s)))]


def value(tag: str, i: int) -> str:
    # Pointer-sized record, like DHT-FRL's {node, path, ts} bundle pointer.
    return json.dumps({"node": f"n{i % 97:03d}.cluster",
                       "path": f"/checkpoints/robot_{i % 20:03d}",
                       "sha1": hashlib.sha1(f"{tag}:{i}".encode()).hexdigest()})


def proc_sample(pid: int) -> tuple[float, float]:
    """(CPU seconds used so far, all threads; resident MB) of a process."""
    try:
        with open(f"/proc/{pid}/stat") as f:
            fields = f.read().rsplit(")", 1)[1].split()
        return (int(fields[11]) + int(fields[12])) / CLK_TCK, rss_mb(pid)
    except OSError:
        import psutil                                    # not Linux (local test)
        proc = psutil.Process(pid)
        t = proc.cpu_times()
        return t.user + t.system, proc.memory_info().rss / 2**20


class Sampler(threading.Thread):
    """Every `interval` s, the CPU (% of one core) and memory of the learner
    and the robot's peer, read from /proc (also while the peer is suspended)
    and tagged with the condition the driver is running."""

    def __init__(self, driver: "Driver", interval: float):
        super().__init__(daemon=True)
        self.d, self.interval = driver, interval
        self.stop_ev = threading.Event()
        self.rows: list[dict] = []

    def run(self) -> None:
        pids = {"sac": self.d.sac_pid, "peer": self.d.peer_pid}
        prev_t, prev = time.time(), {k: proc_sample(p) for k, p in pids.items()}
        while not self.stop_ev.wait(self.interval):
            t = time.time()
            try:
                cur = {k: proc_sample(p) for k, p in pids.items()}
            except Exception:                            # noqa: BLE001  (exited)
                return
            dt = max(1e-6, t - prev_t)
            row = {"t_s": round(t - self.d.t_ref, 3), "condition": self.d.current}
            for k in pids:
                row[f"{k}_cpu_pct"] = round(100 * (cur[k][0] - prev[k][0]) / dt, 2)
                row[f"{k}_rss_mb"] = round(cur[k][1], 1)
            self.rows.append(row)
            prev_t, prev = t, cur


class Load(threading.Thread):
    """Publish/lookup pairs through the robot's peer: op i is a publish of
    record i//2 (even i) or a lookup of it (odd i), one at a time, paced to
    `rate` ops/s or back to back when rate is None."""

    def __init__(self, conn: ProcConn, g: int, rate: float | None, tag: str):
        super().__init__(daemon=True)
        self.conn, self.g, self.rate, self.tag = conn, g, rate, tag
        self.stop_ev = threading.Event()
        self.lat: list[float] = []
        self.failed = 0
        self.error = ""

    def run(self) -> None:
        t_next, i = time.perf_counter(), 0
        try:
            while not self.stop_ev.is_set():
                if self.rate:
                    now = time.perf_counter()
                    if now < t_next:
                        self.stop_ev.wait(t_next - now)
                        continue
                    t_next = max(t_next + 1.0 / self.rate, now - 1.0)
                idx = i // 2
                item = {"key_idx": idx, "g": self.g, "key": f"{self.tag}:{idx}"}
                if i % 2 == 0:
                    cmd, item["value"] = "put_many", value(self.tag, idx)
                else:
                    cmd, item["expect"] = "get_many", value(self.tag, idx)
                r = self.conn.call({"cmd": cmd, "items": [item],
                                    "concurrency": 1})["results"][0]
                self.lat.append(r["ms"])
                self.failed += 0 if r["ok"] else 1
                i += 1
        except Exception as e:                           # noqa: BLE001
            self.error = repr(e)


class Driver:
    def __init__(self, a: argparse.Namespace):
        self.a = a
        self.conds = [c for c in a.conditions.split(",") if c]
        specs = []
        for s in a.ring_procs.split(","):
            node, host, port = s.split(":")
            specs.append((int(node), host, int(port)))
        with ThreadPoolExecutor(max_workers=32) as ex:
            futs = [ex.submit(ProcConn, i, n, h, p, a.connect_timeout)
                    for i, (n, h, p) in enumerate(specs)]
            self.ring = [f.result() for f in futs]
        host, port = a.robot_peer.rsplit(":", 1)
        self.peer = ProcConn(-1, -1, host, int(port), a.connect_timeout)
        self.peer_load = ProcConn(-1, -1, host, int(port), a.connect_timeout)
        self.peer_pid = 0
        self.sac_pid = 0
        self.peer_g = -1
        self.stopped = False
        self.sac: ProcConn | None = None
        self.sampler: Sampler | None = None
        self.current = "setup"          # condition label for the sampler
        self.t_ref = time.time()        # timeline origin, reset before window 1
        self.windows: list[dict] = []
        self.steps: list[dict] = []
        self.meta: dict = {}

    # -- setup -------------------------------------------------------------- #
    def call_all(self, conns: list[ProcConn], req: dict) -> list[dict]:
        with ThreadPoolExecutor(max_workers=min(32, max(1, len(conns)))) as ex:
            return list(ex.map(lambda c: c.call(req), conns))

    def wait_ready(self) -> None:
        t0 = time.time()
        conns = self.ring + [self.peer]
        while True:
            pings = self.call_all(conns, {"cmd": "ping"})
            errs = [p["error"] for p in pings if p.get("error")]
            if errs:
                raise RuntimeError(f"ring failed to start: {errs[:3]}")
            if all(p["ready"] for p in pings):
                break
            if time.time() - t0 > self.a.ready_timeout:
                raise RuntimeError("ring not joined before timeout")
            time.sleep(1.0)
        peers = sum(len(p["alive"]) for p in pings)
        if peers != self.a.ring_size + 1:
            raise RuntimeError(f"expected {self.a.ring_size} ring peers + the "
                               f"robot's, processes report {peers}")
        self.peer_g = pings[-1]["alive"][0]
        self.meta["ready_s"] = round(time.time() - t0, 2)
        print(f"[exp4] ring ready: {self.a.ring_size} peers in {len(self.ring)} "
              f"processes + the robot's peer (g={self.peer_g})", flush=True)

    def refresh(self) -> None:
        need = max(1, min(self.a.ksize, self.a.ring_size))
        w = max(1, self.a.refresh_wave)
        mins = []
        for s in range(0, len(self.ring), w):
            mins += [r["min_contacts"] for r in
                     self.call_all(self.ring[s:s + w],
                                   {"cmd": "refresh", "min_contacts": need})]
        mine = self.peer.call({"cmd": "refresh", "min_contacts": need})
        print(f"[exp4] routing tables refreshed: ring min contacts {min(mins)}, "
              f"robot peer {mine['min_contacts']}", flush=True)
        if min(mins + [mine["min_contacts"]]) < need:
            raise RuntimeError("overlay not formed after rejoin")

    def check_peer(self) -> None:
        load = Load(self.peer_load, self.peer_g, None, "exp4:warm")
        load.start()
        while len(load.lat) < 2 * WARMUP_PAIRS and load.is_alive():
            time.sleep(0.05)
        load.stop_ev.set()
        load.join()
        if load.error or load.failed > WARMUP_PAIRS // 2:
            raise RuntimeError(f"robot peer cannot publish/look up: "
                               f"{load.failed} failed, {load.error}")
        print(f"[exp4] robot peer warm-up: {len(load.lat)} ops, {load.failed} "
              f"failed, median {st.median(load.lat):.2f} ms", flush=True)

    def connect_sac(self) -> None:
        host, port = self.a.sac.rsplit(":", 1)
        self.sac = ProcConn(-2, -1, host, int(port), self.a.sac_timeout)
        info = self.sac.call({"cmd": "info"})
        stats = self.peer.call({"cmd": "stats"})
        self.peer_pid = stats["pid"]
        self.sac_pid = info["pid"]      # host PID: apptainer shares the PID namespace
        self.meta.update(sac=info, peer_pid=self.peer_pid,
                         peer_affinity=cpus_allowed(self.peer_pid),
                         sac_affinity=cpus_allowed(info["pid"]),
                         driver_affinity=cpus_allowed(os.getpid()),
                         cpu_model=cpu_model())
        print(f"[exp4] SAC learner pid {info['pid']} on CPUs "
              f"{self.meta['sac_affinity']} ({info['torch_threads']} torch threads); "
              f"robot peer pid {self.peer_pid} on CPUs {self.meta['peer_affinity']}; "
              f"driver on {self.meta['driver_affinity']}", flush=True)

    # -- measurement -------------------------------------------------------- #
    def suspend(self, on: bool) -> None:
        if hasattr(signal, "SIGSTOP"):
            os.kill(self.peer_pid, signal.SIGSTOP if on else signal.SIGCONT)
        else:                                            # local test on Windows
            import psutil
            proc = psutil.Process(self.peer_pid)
            proc.suspend() if on else proc.resume()
        self.stopped = on

    def window(self, rep: int, slot: int, cond: str, steps: int,
               record: bool = True) -> None:
        s0 = self.peer.call({"cmd": "stats"})
        self.current = cond if record else "warmup"
        if cond == "none":
            self.suspend(True)
        load = None
        if cond in ("rate", "max"):
            load = Load(self.peer_load, self.peer_g,
                        self.a.rate if cond == "rate" else None,
                        f"exp4:r{rep}:{cond}")
            load.start()
        res = self.sac.call({"cmd": "run", "steps": steps})
        if load:
            load.stop_ev.set()
            load.join()
            if load.error:
                raise RuntimeError(f"DHT load failed: {load.error}")
        if cond == "none":
            self.suspend(False)
        self.current = "between"
        s1 = self.peer.call({"cmd": "stats"})
        if not record:
            return
        ms, wall = res["ms"], res["wall_s"]
        t_start = res["t0"] - self.t_ref
        lat = load.lat if load else []
        row = {"repeat": rep, "slot": slot, "condition": cond, "steps": steps,
               "wall_s": round(wall, 4), "steps_per_s": round(steps / wall, 3),
               "p50_ms": quantile(ms, 0.50), "p95_ms": quantile(ms, 0.95),
               "p99_ms": quantile(ms, 0.99), "max_ms": max(ms),
               "sac_cpu_s": round(res["cpu_s"], 4),
               "peer_cpu_s": round(s1["cpu_s"] - s0["cpu_s"], 4),
               "dht_ops": len(lat), "dht_failed": load.failed if load else 0,
               "dht_op_med_ms": round(st.median(lat), 4) if lat else "",
               "dht_ops_per_s": round(len(lat) / wall, 2)}
        # Resident memory at the end of the window: the robot's peer process
        # (one peer) next to the learner it shares the robot with.
        row["peer_rss_mb"] = round(s1["rss_kb"] / 1024, 1)
        row["sac_rss_mb"] = rss_mb(self.sac_pid)
        row["t_start_s"] = round(t_start, 3)
        row["t_end_s"] = round(t_start + wall, 3)
        for f in ("tx_msgs", "rx_msgs", "tx_bytes", "rx_bytes"):
            row[f"peer_{f}"] = s1[f] - s0[f]
        self.windows.append(row)
        t_end, steps_rows = t_start, []
        for i, m in enumerate(ms):
            t_end += m / 1000.0
            steps_rows.append({"repeat": rep, "condition": cond, "step": i,
                               "ms": m, "t_s": round(t_end, 4)})
        self.steps += steps_rows
        print(f"[exp4] repeat {rep} {cond:4s}: {row['steps_per_s']:7.1f} steps/s, "
              f"p50 {row['p50_ms']:.2f} p99 {row['p99_ms']:.2f} ms | peer "
              f"{100 * row['peer_cpu_s'] / wall:5.1f}% of a core, "
              f"{row['dht_ops_per_s']:.1f} DHT ops/s ({row['dht_failed']} failed)",
              flush=True)

    def run(self) -> None:
        self.wait_ready()
        self.refresh()
        self.check_peer()
        self.connect_sac()
        self.t_ref = time.time()
        self.sampler = Sampler(self, self.a.sample_interval)
        self.sampler.start()
        # Throwaway window: settle caches and the allocator before timing.
        self.window(-1, -1, "idle", max(100, self.a.steps // 3), record=False)
        for rep in range(self.a.repeats):
            k = rep % len(self.conds)
            for slot, cond in enumerate(self.conds[k:] + self.conds[:k]):
                self.window(rep, slot, cond, self.a.steps)
        self.stop_sampler()

    def stop_sampler(self) -> None:
        if self.sampler is not None and self.sampler.is_alive():
            self.sampler.stop_ev.set()
            self.sampler.join()

    # -- output ------------------------------------------------------------- #
    def write(self) -> None:
        os.makedirs(self.a.out, exist_ok=True)
        self.stop_sampler()
        timeline = self.sampler.rows if self.sampler else []
        for name, fields, rows in (("exp4_windows.csv", WINDOW_FIELDS, self.windows),
                                   ("exp4_steps.csv", STEP_FIELDS, self.steps),
                                   ("exp4_timeline.csv", TIMELINE_FIELDS, timeline)):
            path = os.path.join(self.a.out, name)
            new = not os.path.exists(path)
            with open(path, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fields)
                if new:
                    w.writeheader()
                w.writerows(rows)
        meta = {k: v for k, v in vars(self.a).items() if k != "ring_procs"}
        meta.update(self.meta, windows=len(self.windows), finished=time.time(),
                    ring_processes=len(self.ring))
        with open(os.path.join(self.a.out, "exp4_meta.jsonl"), "a") as f:
            f.write(json.dumps(meta) + "\n")
        self.summarize()

    def summarize(self) -> None:
        base = {w["repeat"]: w["steps_per_s"] for w in self.windows
                if w["condition"] == "none"}
        for cond in self.conds:
            ws = [w for w in self.windows if w["condition"] == cond]
            if not ws:
                continue
            rel = [100 * (w["steps_per_s"] / base[w["repeat"]] - 1)
                   for w in ws if w["repeat"] in base]
            peer = [100 * w["peer_cpu_s"] / w["wall_s"] for w in ws]
            print(f"[exp4] {cond:4s}: {st.median(w['steps_per_s'] for w in ws):7.1f} "
                  f"steps/s (median of {len(ws)}), change vs none "
                  f"{st.median(rel) if rel else float('nan'):+.2f}% "
                  f"(range {min(rel) if rel else 0:+.2f}..{max(rel) if rel else 0:+.2f}), "
                  f"p99 step {st.median(w['p99_ms'] for w in ws):.2f} ms, peer "
                  f"{st.median(peer):.2f}% of a core", flush=True)

    def quit_all(self) -> None:
        if self.stopped:
            try:
                self.suspend(False)
            except OSError:
                pass

        def one(c: ProcConn | None) -> None:
            if c is None:
                return
            try:
                c.call({"cmd": "quit"}, check=False)
            except Exception:                            # noqa: BLE001
                pass

        with ThreadPoolExecutor(max_workers=32) as ex:
            list(ex.map(one, self.ring + [self.peer, self.sac]))


def rss_mb(pid: int) -> float:
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return round(int(line.split()[1]) / 1024, 1)
    except OSError:
        pass
    try:                                                 # not Linux (local test)
        import psutil
        return round(psutil.Process(pid).memory_info().rss / 2**20, 1)
    except Exception:                                    # noqa: BLE001
        return float("nan")


def cpus_allowed(pid: int) -> str:
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("Cpus_allowed_list:"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return "?"


def cpu_model() -> str:
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return "?"


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--ring-procs", required=True,
                   help="node_index:host:ctrl_port,... one per ring process")
    p.add_argument("--ring-size", type=int, required=True)
    p.add_argument("--robot-peer", required=True, help="host:ctrl_port")
    p.add_argument("--sac", required=True, help="host:port of sac_bench.py")
    p.add_argument("--conditions", default="none,idle,rate,max")
    p.add_argument("--rate", type=float, default=10.0)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--ksize", type=int, default=3)
    p.add_argument("--sample-interval", type=float, default=1.0,
                   help="seconds between CPU/memory samples of the robot")
    p.add_argument("--refresh-wave", type=int, default=8)
    p.add_argument("--robot-cpus", default="")
    p.add_argument("--driver-cpu", default="")
    p.add_argument("--connect-timeout", type=float, default=180.0)
    p.add_argument("--sac-timeout", type=float, default=900.0)
    p.add_argument("--ready-timeout", type=float, default=600.0)
    p.add_argument("--out", required=True)
    p.add_argument("--quit-hosts", action="store_true")
    a = p.parse_args()

    d = None
    try:
        d = Driver(a)
        print(f"[exp4] ring={a.ring_size} k={a.ksize} conditions={a.conditions} "
              f"rate={a.rate} repeats={a.repeats} steps={a.steps} "
              f"robot CPUs={a.robot_cpus} driver CPU={a.driver_cpu}", flush=True)
        d.run()
        d.write()
        return 0
    except Exception as e:                               # noqa: BLE001
        print(f"[exp4] FAILED: {e!r}", file=sys.stderr, flush=True)
        if d is not None and d.windows:
            d.write()
        return 1
    finally:
        if d is not None and a.quit_hosts:
            d.quit_all()


if __name__ == "__main__":
    sys.exit(main())
