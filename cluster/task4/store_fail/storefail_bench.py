"""E7 — measured recovery under host failures (replaces the modeled
single-server curve of the IPDPS Fig. 4c).

For one failure set F (a subset of the testbed hosts), on a freshly started
system, three rendezvous designs each hold M bundles:

  dht_frl   record in the Kademlia ring on the workers (k=3); bundle copies on
            r=2 random workers
  store_rv  record in the 3-member etcd on workers 0-2; bundle copies on r=2
            random workers (same as dht_frl)
  central   record in one Redis on the coordinator; the one bundle copy on the
            coordinator (task3 Exp5 "relay")

Then every host in F fails (its DHT peers quit, its etcd member and Redis are
killed, its bundle directory disappears) and a destination (a surviving
worker) tries, for each bundle, to (1) find the record and (2) pull the bundle
from a listed copy. Success = both. This measures bundle durability, not only
pointer durability (reviewer R1).

    python3 storefail_bench.py publish --state S.json --records 20 --seed 1
    python3 storefail_bench.py fail    --state S.json --failed "n016 n024"
    python3 storefail_bench.py lookup  --state S.json --failed "n016 n024" --out rows.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shlex
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import task4_logic  # noqa: E402,F401  (puts task3 paths on sys.path)
from runner import DHTClient, _SSH_COPY, run_on            # noqa: E402  task3 Exp1
from store_client import EtcdStore                         # noqa: E402
import t4_ssh                                              # noqa: E402

_SSH_COPY = t4_ssh.apply()

BASE = "/tmp/t4_storefail"
# Which DHT design start_dht launched: dht_warm = records on 3 different machines.
DHT_SYS = "dht_warm" if os.environ.get("T4_DHT_DIVERSE", "0") == "1" else "dht_frl"
SYSTEMS = (DHT_SYS, "store_rv", "central")
FIELDS = ["trial", "failed", "n_failed", "coordinator_failed", "workers_failed", "system",
          "record", "found", "fetched", "lookup_ms", "dst"]


def short(n: str) -> str:
    return n.split(".")[0]


def env_hosts():
    coord = os.environ["SERVER_NODE"]
    workers = os.environ["T4_WORKERS"].split()
    return coord, workers


def central():
    import redis
    return redis.Redis(host=os.environ["SERVER_NODE"], port=int(os.environ["T4_CENTRAL_PORT"]),
                       decode_responses=True, socket_timeout=2, socket_connect_timeout=2)


def make_bundle(node: str, d: str, mb: int) -> bool:
    q = shlex.quote(d)
    rr = run_on(node, 0, f"rm -rf {q} && mkdir -p {q} && head -c {mb}M /dev/urandom > {q}/bundle.bin")
    return rr.returncode == 0


def cmd_publish(a) -> None:
    coord, workers = env_hosts()
    rng = random.Random(a.seed)
    dht = DHTClient(os.environ["T4_DHT_HOSTS"])
    # as the main runner: publish only once the whole ring has formed
    dht.wait_ready()
    dht.refresh(min(int(os.environ.get("EXP1_DHT_KSIZE", "3")),
                    len(dht.hosts) * int(os.environ.get("EXP1_DHT_NODES_PER_HOST", "6")) - 1))
    etcd = EtcdStore(os.environ["T4_STORE_ENDPOINTS"].split(","))
    c = central()
    recs = []
    for i in range(a.records):
        key = f"sf:{a.seed}:{i}"
        reps = rng.sample(workers, 2)
        locs = [{"node": n, "path": f"{BASE}/rep/{key}"} for n in reps]
        for loc in locs:
            make_bundle(loc["node"], loc["path"], a.mb)
        val = json.dumps({"locs": locs})
        via = rng.choice(workers)
        put = dht.put(key, val, via)
        ok_e = etcd.put(key, val).get("ok", 0)
        cpath = f"{BASE}/central/{key}"
        make_bundle(coord, cpath, a.mb)
        c.set(key, json.dumps({"locs": [{"node": coord, "path": cpath}]}))
        recs.append({"key": key, "dht_put": put.get("ok", 0), "dht_copies": put.get("copies", 0),
                     "etcd_put": ok_e, "replicas": [short(n) for n in reps]})
    json.dump({"seed": a.seed, "records": recs}, open(a.state, "w"), indent=1)
    print(f"published {len(recs)} records; dht ok {sum(r['dht_put'] for r in recs)}, "
          f"etcd ok {sum(r['etcd_put'] for r in recs)}")


def cmd_fail(a) -> None:
    coord, workers = env_hosts()
    failed = set(a.failed.split())
    dht = DHTClient(os.environ["T4_DHT_HOSTS"])
    for n in sorted(failed):
        is_coord = short(n) == short(coord)
        if not is_coord:
            try:
                dht.call(dht.idx(n), {"cmd": "quit"}, timeout=10)
            except Exception as e:                         # noqa: BLE001
                print(f"  dht quit {short(n)}: {e!r}")
            run_on(n, 0, "pkill -9 -u $(id -u) -f '[e]tcd --name t4e' ; true")
        else:
            run_on(n, 0, f"pkill -9 -u $(id -u) -f '[r]edis-server .*:{os.environ['T4_CENTRAL_PORT']}'; true")
        run_on(n, 0, f"[ -d {BASE} ] && mv {BASE} {BASE}.failed; true")
        print(f"  failed {short(n)}")
    time.sleep(a.settle)


def cmd_lookup(a) -> None:
    coord, workers = env_hosts()
    failed = {short(x) for x in a.failed.split()}
    alive_workers = [w for w in workers if short(w) not in failed]
    st = json.load(open(a.state))
    rows = []
    coord_failed = int(short(coord) in failed)
    base = {"trial": a.trial, "failed": "+".join(sorted(failed)), "n_failed": len(failed),
            "coordinator_failed": coord_failed,
            "workers_failed": sum(short(w) in failed for w in workers)}
    if not alive_workers:
        for rec in st["records"]:
            for system in SYSTEMS:
                rows.append({**base, "system": system, "record": rec["key"], "found": 0,
                             "fetched": 0, "lookup_ms": "", "dst": ""})
        write(a.out, rows)
        return
    dst = alive_workers[0]
    dht = DHTClient(",".join(f"{w}:{os.environ['EXP1_CTRL_PORT']}" for w in alive_workers))
    etcd = EtcdStore([e for e in os.environ["T4_STORE_ENDPOINTS"].split(",")
                      if short(e.split(":")[0]) not in failed] or ["127.0.0.1:1"], timeout=3.0)
    c = central()
    for rec in st["records"]:
        key = rec["key"]
        for system in SYSTEMS:
            t = time.perf_counter()
            try:
                if system == DHT_SYS:
                    got = dht.get(key, dst)
                elif system == "store_rv":
                    got = etcd.get(key)
                else:
                    v = None if coord_failed else c.get(key)
                    got = {"ok": int(v is not None), "value": v}
            except Exception:                              # noqa: BLE001
                got = {"ok": 0}
            ms = (time.perf_counter() - t) * 1000
            fetched = 0
            if got.get("ok"):
                for loc in json.loads(got["value"])["locs"]:
                    if short(loc["node"]) in failed:
                        continue                           # unreachable host
                    q = shlex.quote(loc["path"])
                    dq = shlex.quote(f"{BASE}_fetch/{system}/{key}")
                    src = "" if loc["node"] == dst else f"-e '{_SSH_COPY}' {loc['node']}:"
                    rr = run_on(dst, 0, f"mkdir -p {dq} && rsync -a --timeout=20 {src}{q}/ {dq}/ "
                                        f"&& test -s {dq}/bundle.bin", timeout=60, tries=1)
                    if rr.returncode == 0:
                        fetched = 1
                        break
            rows.append({**base, "system": system, "record": key, "found": int(bool(got.get("ok"))),
                         "fetched": fetched, "lookup_ms": round(ms, 2), "dst": short(dst)})
    run_on(dst, 0, f"rm -rf {BASE}_fetch; true")
    write(a.out, rows)
    for system in SYSTEMS:
        rs = [r for r in rows if r["system"] == system]
        print(f"  {system:9s} found {sum(r['found'] for r in rs)}/{len(rs)} "
              f"recovered {sum(r['fetched'] for r in rs)}/{len(rs)}")


def write(path: str, rows: list) -> None:
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerows(rows)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["publish", "fail", "lookup"])
    p.add_argument("--state", required=True)
    p.add_argument("--records", type=int, default=20)
    p.add_argument("--mb", type=int, default=8)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--failed", default="")
    p.add_argument("--trial", default="0")
    p.add_argument("--settle", type=float, default=3.0)
    p.add_argument("--out", default="storefail.csv")
    a = p.parse_args()
    {"publish": cmd_publish, "fail": cmd_fail, "lookup": cmd_lookup}[a.mode](a)


if __name__ == "__main__":
    main()
