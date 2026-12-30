#!/usr/bin/env python3
"""task3's Exp1 DHT host with host-diverse record placement (dht_warm).

task3 stores a record on the k peers closest to its key; with 6 peers per
machine all k can sit on ONE machine. Here a record goes to the closest peer of
each of T4_DHT_COPIES (3) different machines among the --ksize closest peers
(run with a search width --ksize of 12, so a GET, which visits the same 12
peers, finds any of them). Everything else is task3's file, imported unchanged;
the file name is kept because the kill / clean-up patterns match on it."""
import asyncio
import importlib.util
import os
import sys

BASE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "task3",
                    "exp1_source_failure", "exp1_dht_host.py")
_spec = importlib.util.spec_from_file_location("t3_dht_host", BASE)
base = importlib.util.module_from_spec(_spec)
sys.modules["t3_dht_host"] = base
_spec.loader.exec_module(base)
COPIES = int(os.environ.get("T4_DHT_COPIES", "3"))


def pick_diverse(nodes, target, copies: int) -> list:
    """Closest peer per machine first, then the next closest peers."""
    ranked = sorted(nodes, key=target.distance_to)
    seen, first, rest = set(), [], []
    for n in ranked:
        (rest if n.ip in seen else first).append(n)
        seen.add(n.ip)
    return (first + rest)[:copies]


async def routed_put(server, key: str, value: str):
    dkey = base.digest(key)
    target = base.Node(dkey)
    nearest = server.protocol.router.find_neighbors(target)
    if not nearest:
        return False, 0
    nodes = await base.CountingNodeCrawl(server.protocol, target, nearest,
                                         server.ksize, server.alpha).find()
    if not nodes:
        return False, 0
    res = await asyncio.gather(*(server.protocol.call_store(n, dkey, value)
                                 for n in pick_diverse(nodes, target, COPIES)))
    acks = sum(1 for r in res if r[0] and r[1])
    return acks > 0, acks


base.routed_put = routed_put

if __name__ == "__main__":
    base.main()
