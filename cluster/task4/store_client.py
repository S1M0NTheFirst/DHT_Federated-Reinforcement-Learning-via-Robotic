"""Store-RV: the rendezvous records of DHT-FRL kept in a replicated store
instead of the Kademlia overlay. Same put/get interface as the DHT control
client, so the protocol around it is unchanged.

Backends (T4_STORE_BACKEND):
  etcd   3-member etcd cluster on workers (Raft; a write commits on a
         majority, so it survives one member failure). Talks to etcd's v3
         JSON gateway over plain HTTP (urllib): no extra Python package.
  redis  Redis primary on one worker + one replica on another; a put waits
         for the replica (WAIT 1), a get tries the primary, then the replica.

Endpoints come from T4_STORE_ENDPOINTS="host:port,host:port,...", in order;
a call fails over to the next endpoint on any error.

    python3 store_client.py --selftest   # needs a running backend
"""
from __future__ import annotations

import base64
import json
import os
import time
import urllib.error
import urllib.request


def _b64(s: str) -> str:
    return base64.b64encode(s.encode()).decode()


class EtcdStore:
    def __init__(self, endpoints: list[str], timeout: float = 2.0):
        self.endpoints = endpoints
        self.timeout = timeout

    def _post(self, ep: str, path: str, body: dict) -> dict:
        req = urllib.request.Request(f"http://{ep}{path}", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read() or b"{}")

    def _call(self, path: str, body: dict) -> tuple[dict, str]:
        err = None
        for ep in self.endpoints:
            try:
                return self._post(ep, path, body), ep
            except (urllib.error.URLError, OSError, ValueError) as e:
                err = e
        raise RuntimeError(f"no etcd endpoint answered: {err!r}")

    def put(self, key: str, value: str, via: str = "") -> dict:
        t = time.perf_counter()
        try:
            self._call("/v3/kv/put", {"key": _b64(key), "value": _b64(value)})
        except RuntimeError as e:
            return {"ok": 0, "ms": (time.perf_counter() - t) * 1000, "error": str(e)}
        return {"ok": 1, "ms": (time.perf_counter() - t) * 1000}

    def get(self, key: str, via: str = "") -> dict:
        t = time.perf_counter()
        try:
            res, _ = self._call("/v3/kv/range", {"key": _b64(key)})
        except RuntimeError as e:
            return {"ok": 0, "ms": (time.perf_counter() - t) * 1000, "error": str(e)}
        kvs = res.get("kvs") or []
        ms = (time.perf_counter() - t) * 1000
        if not kvs:
            return {"ok": 0, "ms": ms}
        return {"ok": 1, "ms": ms, "value": base64.b64decode(kvs[0]["value"]).decode()}

    def healthy(self) -> list[bool]:
        out = []
        for ep in self.endpoints:
            try:
                with urllib.request.urlopen(f"http://{ep}/health", timeout=self.timeout) as r:
                    out.append(json.loads(r.read()).get("health") in ("true", True))
            except (urllib.error.URLError, OSError, ValueError):
                out.append(False)
        return out


class RedisStore:
    def __init__(self, endpoints: list[str], timeout: float = 2.0):
        import redis
        self.clients = []
        for ep in endpoints:
            h, p = ep.rsplit(":", 1)
            self.clients.append(redis.Redis(host=h, port=int(p), decode_responses=True,
                                            socket_timeout=timeout,
                                            socket_connect_timeout=timeout))

    def put(self, key: str, value: str, via: str = "") -> dict:
        t = time.perf_counter()
        for c in self.clients:          # primary first; a replica refuses writes
            try:
                c.set(key, value)
                acked = c.wait(1, 1000) if len(self.clients) > 1 else 1
                return {"ok": 1, "ms": (time.perf_counter() - t) * 1000,
                        "replicas_acked": acked}
            except Exception:           # noqa: BLE001
                continue
        return {"ok": 0, "ms": (time.perf_counter() - t) * 1000}

    def get(self, key: str, via: str = "") -> dict:
        t = time.perf_counter()
        for c in self.clients:
            try:
                v = c.get(key)
            except Exception:           # noqa: BLE001
                continue
            ms = (time.perf_counter() - t) * 1000
            return {"ok": int(v is not None), "ms": ms, "value": v}
        return {"ok": 0, "ms": (time.perf_counter() - t) * 1000}

    def healthy(self) -> list[bool]:
        out = []
        for c in self.clients:
            try:
                out.append(bool(c.ping()))
            except Exception:           # noqa: BLE001
                out.append(False)
        return out


def make_store(backend: str | None = None, endpoints: str | None = None):
    backend = backend or os.environ.get("T4_STORE_BACKEND", "etcd")
    eps = [e for e in (endpoints or os.environ["T4_STORE_ENDPOINTS"]).split(",") if e]
    if backend == "etcd":
        return EtcdStore(eps)
    if backend == "redis":
        return RedisStore(eps)
    raise ValueError(f"unknown T4_STORE_BACKEND {backend!r}")


def wait_ready(store, need: int, timeout: float = 120.0) -> list[bool]:
    deadline = time.time() + timeout
    while True:
        h = store.healthy()
        if sum(h) >= need:
            return h
        if time.time() > deadline:
            raise RuntimeError(f"store not ready: health={h}")
        time.sleep(1.0)


if __name__ == "__main__":
    import sys
    if "--selftest" in sys.argv:
        s = make_store()
        print("health:", wait_ready(s, 1, 30))
        print("put:", s.put("t4:selftest", json.dumps({"x": 1})))
        print("get:", s.get("t4:selftest"))
