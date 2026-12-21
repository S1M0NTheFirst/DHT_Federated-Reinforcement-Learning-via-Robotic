#!/usr/bin/env python3
"""Exp3 ring-host process: exp2's dht_ring_host.py, unchanged, under its own
file name so exp3's cleanup (pkill -f exp3_ring_host.py) never touches an exp2
ring running on the same nodes. Exp3 runs several of these per node.

On top of exp2's control commands it adds `stats` (the overlay's runtime cost):
this process's CPU time, resident memory, routing-table size and the DHT
messages/bytes it sent and received. Bytes are UDP payloads (no IP/UDP headers)."""
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "exp2_dht_rendezvous"))

import dht_ring_host as drh  # noqa: E402

NET = {"rx_msgs": 0, "rx_bytes": 0, "tx_msgs": 0, "tx_bytes": 0}


class _CountingTransport:
    """Wraps a peer's UDP transport; every DHT message goes out via sendto."""

    def __init__(self, transport):
        self._t = transport

    def sendto(self, data, addr=None):
        NET["tx_msgs"] += 1
        NET["tx_bytes"] += len(data)
        return self._t.sendto(data, addr)

    def __getattr__(self, name):
        return getattr(self._t, name)


_connection_made = drh.CountingProtocol.connection_made
_datagram_received = drh.CountingProtocol.datagram_received


def _counting_connection_made(self, transport):
    _connection_made(self, _CountingTransport(transport))


def _counting_datagram_received(self, data, addr):
    NET["rx_msgs"] += 1
    NET["rx_bytes"] += len(data)
    _datagram_received(self, data, addr)


drh.CountingProtocol.connection_made = _counting_connection_made
drh.CountingProtocol.datagram_received = _counting_datagram_received

# Welcome a peer once. The library pushes a peer every record it should hold
# each time it hears from it while the peer is not in the routing table; with
# k=3 buckets a full bucket keeps such a peer out, and every store reply makes
# the other side push back, so one pair of peers can loop forever (seen
# locally: ~20k msgs/s on an idle 100-peer ring). Kademlia replicates to a
# peer when it is first learned of, which is what this keeps.
# EXP3_STOCK_WELCOME=1 restores the library behaviour.
_welcome_if_new = drh.CountingProtocol.welcome_if_new


def _welcome_once(self, node):
    welcomed = self.__dict__.setdefault("_exp3_welcomed", set())
    if node.id in welcomed:
        if self.router.is_new_node(node):
            self.router.add_contact(node)    # routing table as before
        return
    welcomed.add(node.id)
    _welcome_if_new(self, node)


if os.environ.get("EXP3_STOCK_WELCOME") != "1":
    drh.CountingProtocol.welcome_if_new = _welcome_once


def rss_kb() -> int:
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1])
    except OSError:
        pass
    try:                                                 # not Linux (local test)
        import psutil
        return psutil.Process().memory_info().rss // 1024
    except Exception:                                    # noqa: BLE001
        return -1


class Exp3RingHost(drh.RingHost):
    async def dispatch(self, req: dict) -> dict:
        if req.get("cmd") == "stats":
            ids = self.alive_ids()
            return {"ok": 1, "pid": os.getpid(), "peers": len(ids),
                    "t": time.time(), "cpu_s": time.process_time(),
                    "rss_kb": rss_kb(),
                    "contacts": sum(drh.contacts(self.nodes[g]) for g in ids),
                    **NET}
        return await super().dispatch(req)


drh.RingHost = Exp3RingHost      # amain() builds the host from this name

if __name__ == "__main__":
    drh.main()
