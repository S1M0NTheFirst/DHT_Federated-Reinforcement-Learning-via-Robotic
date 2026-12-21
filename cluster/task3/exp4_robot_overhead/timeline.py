#!/usr/bin/env python3
"""Exp4 timeline: the overlay's runtime cost on a robot over a normal run.

Same robot as driver.py (the task2 SAC learner, sac_bench.py, and the robot's
own DHT peer pinned to the same CPUs; the other robots' peers on other nodes),
but instead of benchmark windows it runs --minutes of ordinary operation:
  - the learner trains nonstop (sac_bench "run" in --chunk-step calls);
  - the robot migrates every --migrate-every s, first at --first-migration s:
    its peer publishes the robot's bundle record and resolves it (the put and
    get of a DHT-FRL migration);
  - every other robot migrates as often on average (ring-wide
    ring_size / migrate_every migrations/s, Poisson arrivals, each a put and a
    get through random ring peers), so the robot's peer also routes and
    stores records for them;
  - every --sample-interval s: the peer's CPU (its own process_time, ns
    resolution: one migration costs only a few ms of CPU, below /proc's 10 ms
    tick), resident memory and DHT traffic, plus the learner's CPU and memory.
Writes exp4tl_samples.csv, exp4tl_events.csv (every put/get, the robot's and
the ring's), exp4tl_train.csv (one row per training chunk), exp4tl_meta.jsonl;
times in s from the start of the run."""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import statistics as st
import sys
import threading
import time

import driver as d4

SAMPLE_FIELDS = ["t_s", "peer_cpu_pct", "peer_rss_mb", "peer_tx_msgs",
                 "peer_rx_msgs", "peer_kb_per_s", "sac_cpu_pct", "sac_rss_mb",
                 "robot_migrations"]
EVENT_FIELDS = ["t_s", "who", "migration", "op", "ms", "ok", "err", "via_g"]
TRAIN_FIELDS = ["t_start_s", "steps", "wall_s", "steps_per_s", "cpu_s"]


def one_op(conn, cmd: str, g: int, key: str, val: str) -> dict:
    item = {"key_idx": 0, "g": g, "key": key}
    item["value" if cmd == "put_many" else "expect"] = val
    return conn.call({"cmd": cmd, "items": [item], "concurrency": 1})["results"][0]


class PeerSampler(threading.Thread):
    """The robot's peer via its `stats` command (CPU from its own
    process_time, so sub-tick costs show), the learner from /proc."""

    def __init__(self, td: "TimelineDriver", interval: float):
        super().__init__(daemon=True)
        self.td, self.interval = td, interval
        self.stop_ev = threading.Event()
        self.rows: list[dict] = []
        self.error = ""

    def run(self) -> None:
        td = self.td
        try:
            prev = td.peer.call({"cmd": "stats"})
            prev_sac_t, prev_sac = time.time(), d4.proc_sample(td.sac_pid)
            while not self.stop_ev.wait(self.interval):
                cur = td.peer.call({"cmd": "stats"})
                sac_t, sac = time.time(), d4.proc_sample(td.sac_pid)
                dt = max(1e-6, cur["t"] - prev["t"])
                kb = (cur["tx_bytes"] + cur["rx_bytes"]
                      - prev["tx_bytes"] - prev["rx_bytes"]) / 1024
                self.rows.append({
                    "t_s": round(cur["t"] - td.t_ref, 3),
                    "peer_cpu_pct": round(100 * (cur["cpu_s"] - prev["cpu_s"]) / dt, 4),
                    "peer_rss_mb": round(cur["rss_kb"] / 1024, 2),
                    "peer_tx_msgs": cur["tx_msgs"] - prev["tx_msgs"],
                    "peer_rx_msgs": cur["rx_msgs"] - prev["rx_msgs"],
                    "peer_kb_per_s": round(kb / dt, 3),
                    "sac_cpu_pct": round(100 * (sac[0] - prev_sac[0])
                                         / max(1e-6, sac_t - prev_sac_t), 2),
                    "sac_rss_mb": round(sac[1], 1),
                    "robot_migrations": td.migrations_started})
                prev, prev_sac_t, prev_sac = cur, sac_t, sac
        except Exception as e:                           # noqa: BLE001
            self.error = repr(e)


class Trainer(threading.Thread):
    """Keeps the learner training: back-to-back sac_bench runs of `chunk` steps."""

    def __init__(self, td: "TimelineDriver", chunk: int):
        super().__init__(daemon=True)
        self.td, self.chunk = td, chunk
        self.stop_ev = threading.Event()
        self.rows: list[dict] = []
        self.error = ""

    def run(self) -> None:
        try:
            while not self.stop_ev.is_set():
                r = self.td.sac.call({"cmd": "run", "steps": self.chunk})
                self.rows.append({"t_start_s": round(r["t0"] - self.td.t_ref, 3),
                                  "steps": self.chunk, "wall_s": round(r["wall_s"], 4),
                                  "steps_per_s": round(self.chunk / r["wall_s"], 3),
                                  "cpu_s": round(r["cpu_s"], 4)})
        except Exception as e:                           # noqa: BLE001
            self.error = repr(e)


class RingMigrations(threading.Thread):
    """The other robots' migrations: Poisson arrivals at `rate`/s, each a put
    through one random ring peer and a get through another."""

    def __init__(self, td: "TimelineDriver", rate: float, seed: int):
        super().__init__(daemon=True)
        self.td, self.rate = td, rate
        self.rng = random.Random(seed)
        self.stop_ev = threading.Event()
        self.error = ""

    def pick(self):
        conn, alive = self.rng.choice(self.td.ring_alive)
        return conn, self.rng.choice(alive)

    def run(self) -> None:
        td, m = self.td, 0
        t_next = time.time() + self.rng.expovariate(self.rate)
        try:
            while not self.stop_ev.is_set():
                wait = t_next - time.time()
                if wait > 0:
                    self.stop_ev.wait(wait)
                    continue
                t_next = max(t_next + self.rng.expovariate(self.rate), time.time() - 1.0)
                key, val = f"exp4tl:ring:{m}", d4.value("exp4tl:ring", m)
                for op, cmd in (("put", "put_many"), ("get", "get_many")):
                    conn, g = self.pick()
                    t = time.time()
                    r = one_op(conn, cmd, g, key, val)
                    td.events.append({"t_s": round(t - td.t_ref, 3), "who": "ring",
                                      "migration": m, "op": op, "ms": round(r["ms"], 3),
                                      "ok": r["ok"], "err": r.get("err", ""),
                                      "via_g": g})
                m += 1
        except Exception as e:                           # noqa: BLE001
            self.error = repr(e)


class TimelineDriver(d4.Driver):
    def __init__(self, a: argparse.Namespace):
        super().__init__(a)
        self.events: list[dict] = []
        self.migrations_started = 0
        self.ring_alive: list = []
        self.sampler_tl: PeerSampler | None = None
        self.trainer: Trainer | None = None
        self.bg: RingMigrations | None = None

    def migrate_robot(self, m: int) -> None:
        """One migration of this robot through its own peer: put, then get."""
        self.migrations_started += 1
        key, val = f"exp4tl:robot:{m}", d4.value("exp4tl:robot", m)
        for op, cmd in (("put", "put_many"), ("get", "get_many")):
            t = time.time()
            r = one_op(self.peer_load, cmd, self.peer_g, key, val)
            self.events.append({"t_s": round(t - self.t_ref, 3), "who": "robot",
                                "migration": m, "op": op, "ms": round(r["ms"], 3),
                                "ok": r["ok"], "err": r.get("err", ""),
                                "via_g": self.peer_g})
        put, get = self.events[-2], self.events[-1]
        print(f"[exp4tl] t={put['t_s'] / 60:5.1f} min robot migration {m}: put "
              f"{put['ms']:.1f} ms ({'ok' if put['ok'] else put['err']}), get "
              f"{get['ms']:.1f} ms ({'ok' if get['ok'] else get['err']})", flush=True)

    def run(self) -> None:
        a = self.a
        self.wait_ready()
        self.refresh()
        self.check_peer()
        self.connect_sac()
        pings = self.call_all(self.ring, {"cmd": "ping"})
        self.ring_alive = [(c, p["alive"]) for c, p in zip(self.ring, pings) if p["alive"]]
        ring_rate = a.ring_size / a.migrate_every
        print(f"[exp4tl] {a.minutes:g} min: robot migrates every {a.migrate_every:g} s "
              f"(first at {a.first_migration:g} s); the other {a.ring_size} robots "
              f"{ring_rate:.2f} migrations/s in all; samples every "
              f"{a.sample_interval:g} s", flush=True)

        self.t_ref = time.time()
        self.trainer = Trainer(self, a.chunk_steps)
        self.trainer.start()
        self.sampler_tl = PeerSampler(self, a.sample_interval)
        self.sampler_tl.start()
        self.bg = RingMigrations(self, ring_rate, a.seed)
        self.bg.start()

        t_end = self.t_ref + 60 * a.minutes
        t_mig, m = self.t_ref + a.first_migration, 0
        while True:
            now = time.time()
            if now >= t_end:
                break
            for th in (self.trainer, self.sampler_tl, self.bg):
                if th.error:
                    raise RuntimeError(f"{type(th).__name__} failed: {th.error}")
            if now >= t_mig:
                self.migrate_robot(m)
                m += 1
                t_mig += a.migrate_every
                continue
            time.sleep(min(1.0, t_mig - now, t_end - now))
        self.stop_threads()

    def stop_threads(self) -> None:
        for th in (self.bg, self.sampler_tl, self.trainer):
            if th is not None and th.is_alive():
                th.stop_ev.set()
                th.join()

    def write_tl(self) -> None:
        self.stop_threads()
        os.makedirs(self.a.out, exist_ok=True)
        samples = self.sampler_tl.rows if self.sampler_tl else []
        train = self.trainer.rows if self.trainer else []
        for name, fields, rows in (("exp4tl_samples.csv", SAMPLE_FIELDS, samples),
                                   ("exp4tl_events.csv", EVENT_FIELDS, self.events),
                                   ("exp4tl_train.csv", TRAIN_FIELDS, train)):
            with open(os.path.join(self.a.out, name), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fields)
                w.writeheader()
                w.writerows(rows)
        meta = {k: v for k, v in vars(self.a).items() if k != "ring_procs"}
        meta.update(self.meta, mode="timeline", finished=time.time(),
                    ring_processes=len(self.ring), samples=len(samples),
                    events=len(self.events), train_chunks=len(train))
        with open(os.path.join(self.a.out, "exp4tl_meta.jsonl"), "a") as f:
            f.write(json.dumps(meta) + "\n")
        self.summarize_tl(samples, train)

    def summarize_tl(self, samples: list[dict], train: list[dict]) -> None:
        for who in ("robot", "ring"):
            ev = [e for e in self.events if e["who"] == who]
            if not ev:
                continue
            fail = sum(1 for e in ev if not e["ok"])
            med = {op: st.median(e["ms"] for e in ev if e["op"] == op) for op in ("put", "get")
                   if any(e["op"] == op for e in ev)}
            print(f"[exp4tl] {who} migrations: {len({e['migration'] for e in ev})}, "
                  f"{fail} of {len(ev)} ops failed, median put "
                  f"{med.get('put', float('nan')):.1f} ms, get "
                  f"{med.get('get', float('nan')):.1f} ms", flush=True)
        if samples:
            cpu = [s["peer_cpu_pct"] for s in samples]
            rss = [s["peer_rss_mb"] for s in samples]
            kb = [s["peer_kb_per_s"] for s in samples]
            print(f"[exp4tl] robot peer CPU: mean {st.mean(cpu):.3f}%, median "
                  f"{st.median(cpu):.3f}%, max {max(cpu):.2f}% of a core | memory "
                  f"{rss[0]:.1f} -> {rss[-1]:.1f} MB (max {max(rss):.1f}) | traffic mean "
                  f"{st.mean(kb):.2f} KB/s", flush=True)
            print(f"[exp4tl] learner: CPU median {st.median(s['sac_cpu_pct'] for s in samples):.0f}% "
                  f"of a core, memory {samples[0]['sac_rss_mb']:.0f} -> "
                  f"{samples[-1]['sac_rss_mb']:.0f} MB", flush=True)
        if train:
            print(f"[exp4tl] training: {sum(t['steps'] for t in train)} steps in "
                  f"{len(train)} chunks, median {st.median(t['steps_per_s'] for t in train):.1f} "
                  f"steps/s", flush=True)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--ring-procs", required=True,
                   help="node_index:host:ctrl_port,... one per ring process")
    p.add_argument("--ring-size", type=int, required=True)
    p.add_argument("--robot-peer", required=True, help="host:ctrl_port")
    p.add_argument("--sac", required=True, help="host:port of sac_bench.py")
    p.add_argument("--minutes", type=float, default=30.0)
    p.add_argument("--migrate-every", type=float, default=120.0,
                   help="s between this robot's migrations (and, on average, "
                        "between each other robot's)")
    p.add_argument("--first-migration", type=float, default=60.0)
    p.add_argument("--chunk-steps", type=int, default=1000)
    p.add_argument("--sample-interval", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--ksize", type=int, default=3)
    p.add_argument("--refresh-wave", type=int, default=8)
    p.add_argument("--robot-cpus", default="")
    p.add_argument("--driver-cpu", default="")
    p.add_argument("--connect-timeout", type=float, default=180.0)
    p.add_argument("--sac-timeout", type=float, default=900.0)
    p.add_argument("--ready-timeout", type=float, default=600.0)
    p.add_argument("--out", required=True)
    p.add_argument("--quit-hosts", action="store_true")
    p.set_defaults(conditions="")           # used by driver.Driver, not here
    a = p.parse_args()

    d = None
    try:
        d = TimelineDriver(a)
        print(f"[exp4tl] ring={a.ring_size} k={a.ksize} minutes={a.minutes:g} "
              f"migrate_every={a.migrate_every:g}s robot CPUs={a.robot_cpus} "
              f"driver CPU={a.driver_cpu}", flush=True)
        d.run()
        d.write_tl()
        return 0
    except Exception as e:                               # noqa: BLE001
        print(f"[exp4tl] FAILED: {e!r}", file=sys.stderr, flush=True)
        if d is not None and d.sampler_tl is not None:
            d.write_tl()
        return 1
    finally:
        if d is not None and a.quit_hosts:
            d.quit_all()


if __name__ == "__main__":
    sys.exit(main())
