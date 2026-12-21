#!/usr/bin/env python3
"""Exp3 driver: overlay cost vs number of clients. Drives every ring-host
process of one N-peer Kademlia ring (exp2's dht_ring_host.py, several processes
per node) and times publishes and lookups ONE AT A TIME across the whole ring,
so every ring size sees the same offered load. Appends to exp3_ops.csv.

Runtime cost: every ring process is snapshotted (CPU time, memory, DHT
messages/bytes) at the phase boundaries start | after_put | after_get |
after_idle (no ops for --idle s) | after_ctrl (one plain control call per key,
to subtract the benchmark's own per-op control overhead). Appends to
exp3_stats.csv."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import socket
import statistics as st
import sys
import time
from concurrent.futures import ThreadPoolExecutor

# rounds : lookup iterations (hops); each one asks up to alpha peers at once
# rpcs   : messages the op sent
# replicas : copies written (PUT rows only; empty on GET rows)
FIELDS = ["trial", "ksize", "ring_size", "n_nodes", "n_procs", "op", "key_idx",
          "client_node", "client_proc", "node_g", "ms", "ok", "rpcs", "rounds",
          "timeouts", "replicas", "err"]
STAT_FIELDS = ["trial", "ksize", "ring_size", "phase", "ops", "proc", "node",
               "peers", "t", "cpu_s", "rss_kb", "contacts", "rx_msgs",
               "rx_bytes", "tx_msgs", "tx_bytes"]
WARMUP_KEYS = 20


class ProcConn:
    """JSON-lines control connection to one ring-host process."""

    def __init__(self, idx: int, node: int, host: str, port: int,
                 connect_timeout: float):
        self.idx, self.node, self.host, self.port = idx, node, host, port
        self.hostname = host
        self.alive: list[int] = []
        deadline = time.time() + connect_timeout
        while True:
            try:
                self.sock = socket.create_connection((host, port), timeout=10)
                break
            except OSError:
                if time.time() > deadline:
                    raise RuntimeError(f"ring process {idx} at {host}:{port} "
                                       f"never opened its control port")
                time.sleep(1.0)
        self.sock.settimeout(None)
        self.f = self.sock.makefile("rwb")

    def call(self, req: dict, check: bool = True) -> dict:
        self.f.write((json.dumps(req) + "\n").encode())
        self.f.flush()
        line = self.f.readline()
        if not line:
            raise RuntimeError(f"ring process {self.idx} closed the connection")
        resp = json.loads(line)
        if check and not resp.get("ok"):
            raise RuntimeError(f"ring process {self.idx} {req.get('cmd')}: "
                               f"{resp.get('error')}")
        return resp


class Bench:
    def __init__(self, a: argparse.Namespace):
        self.a = a
        self.rng = random.Random(a.seed)
        specs = []
        for s in a.procs.split(","):
            node, host, port = s.split(":")
            specs.append((int(node), host, int(port)))
        with ThreadPoolExecutor(max_workers=32) as ex:
            futs = [ex.submit(ProcConn, i, n, h, p, a.connect_timeout)
                    for i, (n, h, p) in enumerate(specs)]
            self.procs = [f.result() for f in futs]
        self.n_nodes = len({p.node for p in self.procs})
        self.peers: list[tuple[ProcConn, int]] = []
        self.tag = f"exp3:k{a.ksize}:n{a.ring_size}:t{a.trial}"
        self.rows: list[dict] = []
        self.stat_rows: list[dict] = []
        self.stats: dict = {}

    # -- helpers ------------------------------------------------------------ #
    def call_all(self, reqs: dict[int, dict]) -> dict[int, dict]:
        with ThreadPoolExecutor(max_workers=min(32, max(1, len(reqs)))) as ex:
            futs = {i: ex.submit(self.procs[i].call, r) for i, r in reqs.items()}
            return {i: f.result() for i, f in futs.items()}

    def wait_ready(self) -> None:
        t0 = time.time()
        while True:
            pings = self.call_all({p.idx: {"cmd": "ping"} for p in self.procs})
            errs = {i: r["error"] for i, r in pings.items() if r.get("error")}
            if errs:
                raise RuntimeError(f"ring failed to start: {errs}")
            waiting = sum(1 for r in pings.values() if not r["ready"])
            if not waiting:
                break
            if time.time() - t0 > self.a.ready_timeout:
                raise RuntimeError(f"{waiting} of {len(self.procs)} ring processes "
                                   f"not joined after {self.a.ready_timeout}s")
            time.sleep(1.0)
        for i, r in pings.items():
            self.procs[i].alive = r["alive"]
            self.procs[i].hostname = r["host"]
        self.peers = [(p, g) for p in self.procs for g in p.alive]
        if len(self.peers) != self.a.ring_size:
            raise RuntimeError(f"expected {self.a.ring_size} ring peers, "
                               f"processes report {len(self.peers)}")
        self.stats["ready_s"] = round(time.time() - t0, 2)
        print(f"[bench] ring ready: {len(self.peers)} peers in {len(self.procs)} "
              f"processes on {self.n_nodes} nodes ({self.stats['ready_s']}s "
              f"after the control ports opened)", flush=True)

    def refresh(self) -> None:
        # In waves: hundreds of peers crawling at once time each other out, and
        # a timed-out contact is dropped from the routing table.
        t = time.time()
        need = max(1, min(self.a.ksize, self.a.ring_size - 1))
        mins, meds, rejoined = [], [], 0
        w = max(1, self.a.refresh_wave)
        for s in range(0, len(self.procs), w):
            resps = self.call_all({p.idx: {"cmd": "refresh", "min_contacts": need}
                                   for p in self.procs[s:s + w]})
            for r in resps.values():
                mins.append(r["min_contacts"])
                meds.append(r["median_contacts"])
                rejoined += r["rejoined"]
        self.stats.update(refresh_s=round(time.time() - t, 2),
                          contacts_min=min(mins),
                          contacts_median=st.median(meds), rejoined=rejoined)
        print(f"[bench] routing tables refreshed in {self.stats['refresh_s']}s: "
              f"contacts min {min(mins)}, median {st.median(meds)}, "
              f"rejoined {rejoined}", flush=True)
        if min(mins) < need:
            raise RuntimeError(f"overlay not formed: a peer has only {min(mins)} "
                               f"contacts (< {need}) after rejoin")

    def value(self, i: int) -> str:
        # Pointer-sized record, like DHT-FRL's {node, path, ts} bundle pointer.
        return json.dumps({
            "node": f"n{i % 97:03d}.cluster",
            "path": f"/checkpoints/robot_{i % 20:03d}",
            "sha1": hashlib.sha1(f"{self.tag}:{i}".encode()).hexdigest(),
        })

    def key(self, prefix: str, i: int) -> str:
        return f"{self.tag}:{prefix}:{i}"

    def pick_peer(self, exclude_node: int | None = None) -> tuple[ProcConn, int]:
        # Uniform over peers; lookups come from a different node than the
        # publisher whenever the ring spans more than one.
        cands = [pg for pg in self.peers if pg[0].node != exclude_node]
        return self.rng.choice(cands or self.peers)

    def run_op(self, op: str, proc: ProcConn, g: int, item: dict) -> dict:
        cmd = "put_many" if op == "put" else "get_many"
        resp = proc.call({"cmd": cmd, "items": [dict(item, g=g)],
                          "concurrency": 1})
        return resp["results"][0]

    def record(self, op: str, proc: ProcConn, r: dict) -> None:
        row = {k: r.get(k, "") for k in FIELDS}
        row.update(trial=self.a.trial, ksize=self.a.ksize,
                   ring_size=self.a.ring_size, n_nodes=self.n_nodes,
                   n_procs=len(self.procs), op=op, client_node=proc.hostname,
                   client_proc=proc.idx, ms=round(r["ms"], 4))
        if op == "get":
            row["replicas"] = ""
        self.rows.append(row)

    def publish(self, prefix: str, n: int, record: bool) -> dict[int, int]:
        publisher_node: dict[int, int] = {}
        for i in range(n):
            p, g = self.pick_peer()
            r = self.run_op("put", p, g, {"key_idx": i, "key": self.key(prefix, i),
                                          "value": self.value(i)})
            publisher_node[i] = p.node
            if record:
                self.record("put", p, r)
        return publisher_node

    def lookup(self, prefix: str, publisher_node: dict[int, int],
               record: bool) -> None:
        for i in range(len(publisher_node)):
            p, g = self.pick_peer(exclude_node=publisher_node[i])
            r = self.run_op("get", p, g, {"key_idx": i, "key": self.key(prefix, i),
                                          "expect": self.value(i)})
            if record:
                self.record("get", p, r)

    # -- runtime cost ------------------------------------------------------- #
    def snapshot(self, phase: str, ops: int) -> None:
        """Every process's counters at a phase boundary (ops = ops in the phase
        that just ended)."""
        resps = self.call_all({p.idx: {"cmd": "stats"} for p in self.procs})
        for i, r in sorted(resps.items()):
            row = {k: r.get(k, "") for k in STAT_FIELDS}
            row.update(trial=self.a.trial, ksize=self.a.ksize,
                       ring_size=self.a.ring_size, phase=phase, ops=ops,
                       proc=i, node=self.procs[i].hostname)
            self.stat_rows.append(row)

    def control_calls(self, n: int) -> None:
        # Same control round trip as a measured op, minus the DHT work.
        for _ in range(n):
            p, _g = self.pick_peer()
            p.call({"cmd": "ping"})

    # -- run ---------------------------------------------------------------- #
    def run(self) -> None:
        self.wait_ready()
        self.refresh()
        self.lookup("warm", self.publish("warm", WARMUP_KEYS, record=False),
                    record=False)
        n = self.a.keys
        self.snapshot("start", 0)
        publisher_node = self.publish("k", n, record=True)
        self.snapshot("after_put", n)
        self.lookup("k", publisher_node, record=True)
        self.snapshot("after_get", n)
        time.sleep(self.a.idle)
        self.snapshot("after_idle", 0)
        self.control_calls(n)
        self.snapshot("after_ctrl", n)

    def write(self) -> None:
        os.makedirs(self.a.out, exist_ok=True)
        path = os.path.join(self.a.out, "exp3_ops.csv")
        new = not os.path.exists(path)
        with open(path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            if new:
                w.writeheader()
            w.writerows(self.rows)
        meta = {k: v for k, v in vars(self.a).items() if k != "procs"}
        meta.update(self.stats, written_rows=len(self.rows), finished=time.time(),
                    n_nodes=self.n_nodes, n_procs=len(self.procs),
                    peers_per_proc=[len(p.alive) for p in self.procs],
                    nodes=sorted({p.hostname for p in self.procs}))
        with open(os.path.join(self.a.out, "exp3_meta.jsonl"), "a") as f:
            f.write(json.dumps(meta) + "\n")
        if self.stat_rows:
            path = os.path.join(self.a.out, "exp3_stats.csv")
            new = not os.path.exists(path)
            with open(path, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=STAT_FIELDS)
                if new:
                    w.writeheader()
                w.writerows(self.stat_rows)
        self.summarize()

    def summarize(self) -> None:
        for op in ("put", "get"):
            rs = [r for r in self.rows if r["op"] == op]
            if not rs:
                continue
            ok = [r for r in rs if r["ok"]]
            ms = sorted(r["ms"] for r in ok)
            lat = (f"median {st.median(ms):7.3f} ms p95 "
                   f"{ms[min(len(ms) - 1, int(0.95 * len(ms)))]:7.3f} ms"
                   if ms else "no successful ops")
            hops = (f" hops~{st.mean(r['rounds'] for r in ok):.2f} "
                    f"rpcs~{st.mean(r['rpcs'] for r in ok):.1f}" if ok else "")
            print(f"[bench] N={self.a.ring_size:4d} t={self.a.trial} {op} "
                  f"n={len(rs):4d} success={100.0 * len(ok) / len(rs):6.1f}% "
                  f"{lat}{hops}", flush=True)
        self.summarize_cost()

    def summarize_cost(self) -> None:
        snap: dict[str, dict] = {}
        for r in self.stat_rows:
            d = snap.setdefault(r["phase"], {"cpu_s": 0.0, "tx_bytes": 0,
                                             "tx_msgs": 0, "rss_kb": []})
            d["cpu_s"] += r["cpu_s"]
            d["tx_bytes"] += r["tx_bytes"]
            d["tx_msgs"] += r["tx_msgs"]
            d["rss_kb"].append(r["rss_kb"])
        if "after_ctrl" not in snap:
            return
        n = max(1, self.a.keys)
        ctrl_ms = 1000 * (snap["after_ctrl"]["cpu_s"] - snap["after_idle"]["cpu_s"]) / n
        for op, a, b in (("put", "start", "after_put"),
                         ("get", "after_put", "after_get")):
            cpu = 1000 * (snap[b]["cpu_s"] - snap[a]["cpu_s"]) / n
            msgs = (snap[b]["tx_msgs"] - snap[a]["tx_msgs"]) / n
            kb = (snap[b]["tx_bytes"] - snap[a]["tx_bytes"]) / n / 1024
            print(f"[bench] N={self.a.ring_size:4d} t={self.a.trial} {op} cost: "
                  f"{msgs:.1f} msgs {kb:.2f} KB, CPU {cpu - ctrl_ms:.3f} ms/op "
                  f"(all peers, net of {ctrl_ms:.3f} ms control call)", flush=True)
        idle_cpu = snap["after_idle"]["cpu_s"] - snap["after_get"]["cpu_s"]
        idle_msgs = snap["after_idle"]["tx_msgs"] - snap["after_get"]["tx_msgs"]
        rss = sorted(snap["after_ctrl"]["rss_kb"])
        core_pct = 100 * idle_cpu / max(1e-9, self.a.idle) / self.a.ring_size
        print(f"[bench] N={self.a.ring_size:4d} t={self.a.trial} idle "
              f"{self.a.idle:.0f}s: {core_pct:.4f}% of a core per peer, "
              f"{idle_msgs} msgs; RSS per process median "
              f"{rss[len(rss) // 2] / 1024:.1f} MB", flush=True)

    def quit_hosts(self) -> None:
        def one(p: ProcConn) -> None:
            try:
                p.call({"cmd": "quit"}, check=False)
            except Exception:                            # noqa: BLE001
                pass

        with ThreadPoolExecutor(max_workers=32) as ex:
            list(ex.map(one, self.procs))


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--procs", required=True,
                   help="node_index:host:ctrl_port,... one per ring process")
    p.add_argument("--ring-size", type=int, required=True)
    p.add_argument("--ksize", type=int, required=True)
    p.add_argument("--keys", type=int, default=500)
    p.add_argument("--trial", type=int, default=1)
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--refresh-wave", type=int, default=8)
    p.add_argument("--idle", type=float, default=30.0,
                   help="seconds without ops between the lookups and the "
                        "after_idle snapshot")
    p.add_argument("--connect-timeout", type=float, default=180.0)
    p.add_argument("--ready-timeout", type=float, default=600.0)
    p.add_argument("--out", required=True)
    p.add_argument("--quit-hosts", action="store_true")
    a = p.parse_args()

    b = None
    try:
        b = Bench(a)
        print(f"[bench] ring={a.ring_size} k={a.ksize} trial={a.trial} "
              f"keys={a.keys} processes={len(b.procs)} nodes={b.n_nodes}",
              flush=True)
        b.run()
        b.write()
        return 0
    except Exception as e:                               # noqa: BLE001
        print(f"[bench] FAILED: {e!r}", file=sys.stderr, flush=True)
        if b is not None and b.rows:
            b.write()
        return 1
    finally:
        if b is not None and a.quit_hosts:
            b.quit_hosts()


if __name__ == "__main__":
    sys.exit(main())
