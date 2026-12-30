"""
Task4 runner (host side, on the coordinator): one FL fleet run of one
(study, condition, seed) on the new testbed — 1 coordinator + N workers,
bundle replicas on workers only, destinations drawn at migration time.

Everything cluster-facing (robot launch and SIGKILL, bundle copies, DHT
client, warm-up, fleet start, ssh helpers) is task3's Exp1 runner, imported;
three module globals are pointed at the task4 files (worker, Flower server,
kill-script pattern). The migration is task4_logic.run_migration.

Env (from run.sh): the task2/cluster vars (SERVER_NODE, REDIS_*, FLOWER_PORT,
NUM_CLIENTS, ROBOTS_PER_NODE, ...), T4_WORKERS="n1 n2 n3 n4", T4_STUDY,
T4_CONDITION (also EXP1_CONDITION), T4_SEED, T4_REPLICAS, T4_DHT_HOSTS,
T4_STORE_BACKEND / T4_STORE_ENDPOINTS, T4_PERIODIC_EVERY, T4_ZOMBIE_ROUNDS,
T4_CRASH_WINDOW, and Exp1's EXP1_* timeouts.
"""
from __future__ import annotations

import csv
import json
import logging
import os
import re
import shlex
import sys
import threading
import time

import redis

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import task4_logic as L                                   # noqa: E402  (sets task3 paths)
import runner as e1                                       # noqa: E402  task3 Exp1 runner
from runner import (                                      # noqa: E402
    ClusterConfig, ClusterOps, DHTClient, _SSH_COPY, apptainer_instance_name,
    close_all_ssh_masters_fast, current_node, install_signal_handlers,
    launch_exp1_flower, launch_exp1_robot, live_status_loop, run_copy, run_on,
    snapshot_task_logs, start_fleet, terminate_all_tracked, update_node, warm_up,
)
from exp1_logic import fill_recovery                      # noqa: E402
from exp6_runner import GuessPreCopies                    # noqa: E402
from store_client import make_store, wait_ready           # noqa: E402
import t4_ssh                                             # noqa: E402

_SSH_COPY = t4_ssh.apply()        # copies + commands reuse per-node-pair ssh masters

LOG = logging.getLogger("t4_runner")

# Point Exp1's helpers at the task4 worker / server. The kill script matches the
# worker's argv exactly (see runner._KILL_SH), so the file name must change too.
e1.WORKER_PY = "/cluster_app/task4/task4_worker.py"
e1.FLOWER_PY = "/cluster_app/task4/task4_flower_server.py"
_KILL_T4 = e1._KILL_SH.replace("exp1_worker", "task4_worker")


def _kill_script_t4(cid: int, tag: str, hint_pid: str = "", keep_pid: str = "") -> str:
    hint = hint_pid if hint_pid.isdigit() else ""
    keep = keep_pid if keep_pid.isdigit() else ""
    return (_KILL_T4.replace("__CID__", str(int(cid))).replace("__TAG__", shlex.quote(tag))
            .replace("__HINT__", hint).replace("__KEEP__", keep))


e1.kill_script = _kill_script_t4


def t4_env(epoch: int) -> dict:
    return {"T4_EPOCH": str(epoch),
            "T4_PERIODIC_EVERY": os.environ.get("T4_PERIODIC_EVERY_EFFECTIVE", "0"),
            "T4_ZOMBIE_ROUNDS": os.environ.get("T4_ZOMBIE_ROUNDS_EFFECTIVE", "0"),
            "T4_EARLY": os.environ.get("T4_EARLY_EFFECTIVE", "0"),
            "T4_PRECRASH": str(int(os.environ.get("T4_STUDY") == "precrash")),
            "EXP1_DIR": "/cluster_app/task3/exp1_source_failure"}


class FailoverDHT(DHTClient):
    """rvfail: a put/get goes to the DHT peer process on `via` first and, if
    that host's peers are down, to the next live host (a real client would
    bootstrap through any known peer; the store client fails over the same
    way). Never raises: a call no host answers returns ok=0 with its time."""

    def _any(self, via: str, req: dict) -> dict:
        try:
            first = self.idx(via)
        except KeyError:
            first = 0
        order = [first] + [i for i in range(len(self.hosts)) if i != first]
        t0, err = time.time(), None
        for n_try, i in enumerate(order):
            try:
                out = self.call(i, req, timeout=30.0)
                out.setdefault("ms", (time.time() - t0) * 1000)
                out["failover"] = n_try
                return out
            except Exception as e:                       # noqa: BLE001
                err = e
        LOG.warning("[DHT] no host answered %s (%r)", req.get("cmd"), err)
        return {"ok": 0, "ms": (time.time() - t0) * 1000, "failover": len(order)}

    def put(self, key: str, value: str, via: str) -> dict:
        return self._any(via, {"cmd": "put", "key": key, "value": value})

    def get(self, key: str, via: str) -> dict:
        return self._any(via, {"cmd": "get", "key": key})


def kill_rendezvous(hosts: list[str]) -> dict:
    """rvfail: SIGKILL the DHT peer process and the etcd member on each host
    (the robots there keep running). Returns {host: what is left running}."""
    pat = "e[x]p1_dht_host[.]py|[e]tcd --name t4e"
    left = {}
    for n in hosts:
        run_on(n, 0, f"pkill -9 -u $(id -u) -f '{pat}'; sleep 1; true", timeout=20)
        rr = run_on(n, 0, f"pgrep -u $(id -u) -fc '{pat}' || true", timeout=20)
        left[n.split(".")[0]] = (rr.stdout or "").strip() or "?"
    return left


class T4Config(ClusterConfig):
    """N worker nodes; there is no single "other node"."""

    def __init__(self) -> None:
        super().__init__()
        self.client_nodes = os.environ["T4_WORKERS"].split()

    def other_node(self, node: str) -> str:
        raise RuntimeError("task4 has no fixed destination: use the migration plan")


# --------------------------------------------------------------------------- #
# Periodic copies (periodic / dht_periodic).                                   #
# --------------------------------------------------------------------------- #
class SourceDeaths:
    """When each source died, per robot and epoch (= migration index of the crash).
    A background copy counts only if it completed before that, the same rule
    task4_logic.from_source applies to every other transfer from the source."""

    def __init__(self) -> None:
        self._t: dict = {}

    def died(self, rid: str, epoch: int) -> None:
        self._t.setdefault((rid, int(epoch)), time.perf_counter())

    def by(self, info: dict, t: float | None = None) -> bool:
        """Was the source that announced `info` dead at time t (default: now)?"""
        d = self._t.get((info["robot_id"], int(info.get("epoch", -1))))
        return d is not None and d <= (time.perf_counter() if t is None else t)


class PeriodicCopies:
    """The worker announces a periodic bundle (t4_periodic:<robot>) after every
    n-th fit; a background thread on each of r workers pulls it from the
    robot's node (incremental rsync into a staging dir, then an atomic swap).
    latest(rid) = the newest round held complete by at least one worker. Every
    copy's time and bytes go to periodic_copies.csv (the steady-state cost)."""
    FIELDS = ["robot_id", "round", "src", "targets", "ok_nodes", "ms", "bytes_received",
              "bundle_bytes", "save_ms", "skipped_busy", "t"]

    def __init__(self, cfg: T4Config, r_copies: int, seed: int, results_dir: str):
        self.cfg, self.r_copies, self.seed = cfg, r_copies, seed
        self.lock = threading.Lock()
        self.latest_by: dict = {}       # rid -> {"round", "nodes", ...}
        self.busy: set = set()
        self.deaths = SourceDeaths()
        self.path = os.path.join(results_dir, "periodic_copies.csv")
        with open(self.path, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=self.FIELDS).writeheader()

    def dir_of(self, rid: str) -> str:
        return f"{self.cfg.checkpoint_base}/periodic/{rid}"

    def _row(self, row: dict) -> None:
        with self.lock, open(self.path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=self.FIELDS).writerow(row)

    def start(self, info: dict) -> None:
        rid = info["robot_id"]
        cid = int(rid.split("_")[1])
        rd = int(info.get("round", -1))
        with self.lock:
            if rid in self.busy:
                skip = True
            else:
                skip = False
                self.busy.add(rid)
        src = current_node(rid)
        if skip:
            self._row({"robot_id": rid, "round": rd, "src": src.split(".")[0],
                       "skipped_busy": 1, "save_ms": info.get("save_ms", ""),
                       "t": round(time.time(), 3)})
            return
        targets = L.periodic_set(self.seed, cid, rd, src, self.cfg.client_nodes, self.r_copies)
        chk = f"{self.cfg.checkpoint_base}/{apptainer_instance_name(cid)}/{rid}.per"
        d = self.dir_of(rid)

        def one(node: str, res: dict) -> None:
            q, qs, qc = shlex.quote(d), shlex.quote(d + ".stage"), shlex.quote(chk)
            cmd = (f"mkdir -p {shlex.quote(os.path.dirname(d))} && rm -rf {qs} && "
                   f"{{ [ -d {q} ] && cp -a {q} {qs} || mkdir -p {qs}; }} && "
                   f"rsync -a --delete --stats --timeout=30 -e '{_SSH_COPY}' "
                   f"{src}:{qc}/ {qs}/ && test -f {qs}/manifest.json")
            what = f"{rid} periodic r{rd} -> {node.split('.')[0]}"
            rr = run_copy(node, cid, cmd, what, timeout=60)
            ok, size = rr.returncode == 0, 0
            if ok and self.deaths.by(info):     # finished after the source died: no copy,
                ok = False                      # the previous one stays in place
                LOG.info("[%s] periodic copy r%d on %s discarded: source died first",
                         rid, rd, node.split(".")[0])
            if ok:
                sw = run_copy(node, cid, f"rm -rf {q} && mv {qs} {q} && du -sb {q} | cut -f1",
                              what + " (swap)", timeout=60)
                last = (sw.stdout or "").strip().splitlines()[-1:]
                ok = sw.returncode == 0
                size = int(last[0]) if ok and last and last[0].isdigit() else 0
            res[node] = {"ok": ok, "rx": rx_bytes(rr.stdout), "size": size}

        def work() -> None:
            t = time.perf_counter()
            res: dict = {}
            ths = [threading.Thread(target=one, args=(n, res), daemon=True) for n in targets]
            for th in ths:
                th.start()
            for th in ths:
                th.join(200)
            ok_nodes = [n for n in targets if res.get(n, {}).get("ok")]
            with self.lock:
                self.busy.discard(rid)
                if ok_nodes:
                    self.latest_by[rid] = {
                        "round": rd, "nodes": ok_nodes, "dir": d,
                        "replay_entries": int(info.get("replay_entries", -1)),
                        "train_step": int(info.get("train_step", -1))}
            self._row({"robot_id": rid, "round": rd, "src": src.split(".")[0],
                       "targets": "+".join(n.split(".")[0] for n in targets),
                       "ok_nodes": "+".join(n.split(".")[0] for n in ok_nodes),
                       "ms": round((time.perf_counter() - t) * 1000, 1),
                       "bytes_received": sum(v.get("rx", 0) for v in res.values()),
                       "bundle_bytes": max([v.get("size", 0) for v in res.values()] or [0]),
                       "save_ms": info.get("save_ms", ""), "skipped_busy": 0,
                       "t": round(time.time(), 3)})

        threading.Thread(target=work, daemon=True).start()

    def latest(self, rid: str) -> dict | None:
        with self.lock:
            v = self.latest_by.get(rid)
            return dict(v, nodes=list(v["nodes"])) if v else None


def rx_bytes(out: str) -> int:
    m = re.search(r"Total bytes received:\s*([\d,]+)", out or "")
    return int(m.group(1).replace(",", "")) if m else 0


class EarlyReplicas:
    """dht_warm / store_warm (dht_warm2: also one round earlier): one round before
    a planned migration the worker announces its bundle (t4_early:<robot>); r
    workers pull it (incremental rsync, staging dir + swap) and an early record
    is published in the DHT (`dht`) or the store."""

    def __init__(self, cfg: T4Config, r_copies: int, seed: int, dht, tag: str, count_of):
        self.cfg, self.r_copies, self.seed = cfg, r_copies, seed
        self.dht, self.tag, self.count_of = dht, tag, count_of
        self.lock = threading.Lock()
        self.state: dict = {}
        self.deaths = SourceDeaths()

    def start(self, info: dict) -> None:
        rid = info["robot_id"]
        cid, k = int(rid.split("_")[1]), self.count_of(rid)
        src = current_node(rid)
        targets = L.early_set(self.seed, cid, k, src, self.cfg.client_nodes, self.r_copies)
        chk = f"{self.cfg.checkpoint_base}/{apptainer_instance_name(cid)}/{rid}.early"
        d = f"{self.cfg.checkpoint_base}/early/{rid}"
        st = {"for_round": int(info["for_round"]), "round": int(info["round"]), "dir": d,
              "replay_entries": int(info.get("replay_entries", -1)), "nodes": [],
              "bytes": 0, "ms": 0.0, "ready": False, "done": threading.Event()}
        with self.lock:
            self.state[rid] = st
        res: dict = {}

        def one(node: str) -> None:
            q, qs, qc = shlex.quote(d), shlex.quote(d + ".stage"), shlex.quote(chk)
            rr = run_copy(node, cid,
                          f"mkdir -p {shlex.quote(os.path.dirname(d))} && rm -rf {qs} && "
                          f"{{ [ -d {q} ] && cp -a {q} {qs} || mkdir -p {qs}; }} && "
                          f"rsync -a --delete --stats --timeout=30 -e '{_SSH_COPY}' "
                          f"{src}:{qc}/ {qs}/ && test -f {qs}/manifest.json",
                          f"{rid} early copy -> {node.split('.')[0]}", timeout=60)
            ok = rr.returncode == 0
            if self.deaths.by(info):            # finished after the source died: no copy,
                ok = False                      # the previous one stays in place
                LOG.info("[%s] early copy on %s discarded: source died first",
                         rid, node.split(".")[0])
            if ok:
                sw = run_copy(node, cid, f"rm -rf {q} && mv {qs} {q}",
                              f"{rid} early copy (swap) {node.split('.')[0]}", timeout=60)
                ok = sw.returncode == 0
            res[node] = (ok, rx_bytes(rr.stdout))

        def work() -> None:
            t = time.perf_counter()
            try:
                ths = [threading.Thread(target=one, args=(n,), daemon=True) for n in targets]
                for th in ths:
                    th.start()
                for th in ths:
                    th.join(130)
                nodes = [n for n in targets if res.get(n, (False, 0))[0]]
                st["bytes"] = sum(v[1] for v in res.values())
                put = {"ok": 0}
                if nodes and self.deaths.by(info):
                    LOG.info("[%s] early record not published: source died first", rid)
                    nodes = []                  # a dead source publishes nothing
                if nodes:
                    put = self.dht.put(L.record_key(rid, k, self.tag) + ":early", json.dumps({
                        "locs": [{"node": n, "path": d, "role": "early"} for n in nodes],
                        "round": st["round"], "replay_entries": st["replay_entries"]}), src)
                st["ms"] = (time.perf_counter() - t) * 1000
                st["nodes"], st["ready"] = nodes, bool(nodes)
                LOG.info("[%s] early copies (round %s) on %s: %.1f MB, %.0f ms, record ok=%s",
                         rid, st["round"], [n.split(".")[0] for n in nodes],
                         st["bytes"] / 2 ** 20, st["ms"], put.get("ok"))
            except Exception as e:                       # noqa: BLE001
                LOG.error("[%s] early copy failed: %r", rid, e)
            finally:
                st["done"].set()

        threading.Thread(target=work, daemon=True).start()

    def status(self, rid: str, fl_round: int) -> dict | None:
        """The copies for the migration at fl_round, if already complete (never waits)."""
        with self.lock:
            st = self.state.get(rid)
        return st if st and st["ready"] and st["for_round"] == fl_round else None


# --------------------------------------------------------------------------- #
# Real actions for task4_logic.run_migration.                                  #
# --------------------------------------------------------------------------- #
class T4Ops(ClusterOps):
    def __init__(self, cfg, r, dht, store, ev, tag, probe_timeout, files, precopy,
                 periodic: PeriodicCopies | None, zombie: bool,
                 early: EarlyReplicas | None = None):
        super().__init__(cfg, r, dht, ev, tag, probe_timeout, files, precopy)
        self.store, self.periodic, self.zombie = store, periodic, zombie
        self.early = early

    def early_status(self) -> dict | None:
        return self.early.status(self.ev.robot_id, self.ev.fl_round) if self.early else None

    def sync_replica(self, src: str, src_dir: str, node: str, early_dir: str,
                     dst_dir: str) -> tuple[bool, int]:
        """dst_dir := the early copy + the differences from the source. Hard
        links are safe: rsync replaces a changed file by rename, never in place."""
        q, qe = shlex.quote(dst_dir), shlex.quote(early_dir)
        rr = run_copy(node, self.cid,
                      f"mkdir -p {shlex.quote(os.path.dirname(dst_dir))} && rm -rf {q} && "
                      f"cp -al {qe} {q} && rsync -a --delete --stats --timeout=30 "
                      f"-e '{_SSH_COPY}' {src}:{shlex.quote(src_dir)}/ {q}/",
                      f"{self.ev.robot_id} delta -> {node.split('.')[0]}")
        return rr.returncode == 0, rx_bytes(rr.stdout)

    def early_fetch(self, key: str) -> dict:
        """dst := the early copy, located through the DHT record (never from
        the runner's own state), staging dir + rename."""
        ev = self.ev
        got = self.rv_get(key, ev.dst)
        if not got.get("ok"):
            return {"ok": False, "found": False}
        rec = json.loads(got["value"])
        stage, bundle = shlex.quote(ev.dst_bundle + ".estage"), shlex.quote(ev.dst_bundle)
        for loc in sorted(rec["locs"], key=lambda x: x["node"] != ev.dst):
            node, q = loc["node"], shlex.quote(loc["path"])
            if node == ev.src or loc.get("role") == "src":      # a dead source's storage
                continue
            copy = (f"cp -a {q}/. {stage}/" if node == ev.dst else
                    f"rsync -a --timeout=30 -e '{_SSH_COPY}' {node}:{q}/ {stage}/")
            rr = run_copy(ev.dst, self.cid,
                          f"rm -rf {stage} && mkdir -p {stage} && {copy} && "
                          f"test -f {stage}/manifest.json && rm -rf {bundle} && "
                          f"mv {stage} {bundle}",
                          f"{ev.robot_id} early {node.split('.')[0]}->{ev.dst.split('.')[0]}")
            if rr.returncode == 0:
                return {"ok": True, "found": True, "node": node, "round": rec.get("round", ""),
                        "replay_entries": rec.get("replay_entries", -1)}
        return {"ok": False, "found": True}

    # ---- precrash study --------------------------------------------------------
    def recorded_fetch(self, keys: list) -> dict:
        """dst := the first copy of L.older_keys that a published record leads to."""
        t0, found = time.perf_counter(), False
        for key, what in keys:
            got = self.early_fetch(key)
            found = found or bool(got.get("found"))
            if got["ok"]:
                LOG.info("[%s] recovered from %s on %s", self.ev.robot_id, key,
                         got["node"].split(".")[0])
                return dict(got, what=what, ms=(time.perf_counter() - t0) * 1000)
        return {"ok": False, "found": found, "ms": (time.perf_counter() - t0) * 1000}

    def precopy_at_crash(self) -> dict | None:
        """App-CR warm: its pre-copy, if complete right now and on the destination."""
        with self.precopy.lock:
            st = self.precopy.state.get(self.ev.robot_id)
        if (st is None or not st["done"].is_set() or not st["ok"]
                or st["for_round"] != self.ev.fl_round or st["dst"] != self.ev.dst):
            return None
        return {k: v for k, v in st.items() if k != "done"}

    def progress(self) -> dict:
        """The last fit the (now dead) source completed. Its pending announcements
        are dropped: a dead source starts nothing."""
        rid = self.ev.robot_id
        self.r.delete(*(f"{k}:{rid}" for k in (
            "migration_request", "ready_for_criu", "probe_pre", "exp1_precopy",
            "t4_early", "t4_periodic")))
        info = json.loads(self.r.get(f"t4_progress:{rid}") or "{}")
        if info.get("epoch") != self.ev.migration_index:
            LOG.error("[%s] no progress report of epoch %d: %s", rid,
                      self.ev.migration_index, info)
            return {}
        return info

    def rv_put(self, key: str, value: str, via: str) -> dict:
        if self.store is not None:
            return self._store_call(self.store.put, key, value, via)
        return self.dht_put(key, value, via)

    def rv_get(self, key: str, via: str) -> dict:
        if self.store is not None:
            return self._store_call(self.store.get, key, via)
        return self.dht_get(key, via)

    def _store_call(self, fn, *args) -> dict:
        """A store that no endpoint answers (e.g. etcd without quorum) is a
        failed put/get (ok=0, with the time it cost), not a runner error."""
        t0 = time.time()
        try:
            return fn(*args)
        except Exception as e:                           # noqa: BLE001
            LOG.warning("[%s] store %s failed: %r", self.ev.robot_id, fn.__name__, e)
            return {"ok": 0, "ms": (time.time() - t0) * 1000}

    def periodic_fetch(self) -> dict:
        """dst := the newest complete periodic copy, pulled from a worker that
        holds it (never the source). Staging dir + rename: only a complete copy
        becomes the bundle."""
        ev = self.ev
        if self.periodic is None:
            return {"ok": False}
        lat = self.periodic.latest(ev.robot_id)
        if not lat:
            return {"ok": False}
        stage = shlex.quote(ev.dst_bundle + ".perstage")
        bundle = shlex.quote(ev.dst_bundle)
        q = shlex.quote(lat["dir"])
        for node in sorted(lat["nodes"], key=lambda n: n != ev.dst):    # local first
            if node == ev.src:
                continue
            if node == ev.dst:
                copy = f"cp -a {q}/. {stage}/"
            else:
                copy = f"rsync -a --timeout=30 -e '{_SSH_COPY}' {node}:{q}/ {stage}/"
            rr = run_copy(ev.dst, self.cid,
                          f"rm -rf {stage} && mkdir -p {stage} && {copy} && "
                          f"test -f {stage}/manifest.json && rm -rf {bundle} && "
                          f"mkdir -p {shlex.quote(os.path.dirname(ev.dst_bundle))} && "
                          f"mv {stage} {bundle}",
                          f"{ev.robot_id} periodic copy {node.split('.')[0]}->"
                          f"{ev.dst.split('.')[0]}")
            if rr.returncode == 0:
                return {"ok": True, "node": node, **lat}
        return {"ok": False}

    def kill_source(self) -> bool:
        if self.zombie:
            LOG.warning("[%s] P1 study: source on %s is NOT stopped (zombie)",
                        self.ev.robot_id, self.ev.src)
            return True
        for bg in (self.early, self.periodic):
            if bg is not None:
                bg.deaths.died(self.ev.robot_id, self.ev.migration_index)
        ok = super().kill_source()
        run_on(self.ev.src, self.ev.cid, f"rm -rf {shlex.quote(self.ev.src_bundle + '.per')} "
                                         f"{shlex.quote(self.ev.src_bundle + '.per.new')} "
                                         f"{shlex.quote(self.ev.src_bundle + '.early')}")
        return ok

    def launch(self, restore: bool) -> None:
        ev = self.ev
        epoch = ev.migration_index + 1
        self.r.set(f"t4_epoch:{ev.robot_id}", str(epoch), ex=86400)     # the fence
        self.r.delete(f"probe_metrics:{ev.robot_id}")
        env = {"EXP1_RELAUNCH": "1", **t4_env(epoch)}
        if env["T4_PRECRASH"] == "1":       # it has moved: no second move at that round
            env["T4_SKIP_ROUND"] = str(ev.fl_round)
        if restore:
            env["RESTORE_DIR"] = f"/checkpoints/{ev.robot_id}"
        LOG.info("[%s] relaunch on %s (%s, epoch %d)", ev.robot_id, ev.dst,
                 "restore" if restore else "cold", epoch)
        self.proc = launch_exp1_robot(self.cfg, ev.dst, ev.cid, self.tag, env, mux=False)


# --------------------------------------------------------------------------- #
def main() -> int:
    install_signal_handlers()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout)])
    study = os.environ["T4_STUDY"]
    cond = os.environ["T4_CONDITION"]
    if study not in L.STUDIES or cond not in L.STUDY_CONDITIONS[study]:
        LOG.error("FATAL: condition %s not part of study %s", cond, study)
        return 2
    spec = L.CONDITIONS[cond]
    seed = int(os.environ.get("T4_SEED", "0"))
    S = L.seeds_for(seed)
    tag = os.environ["CONDITION"]                    # t4_<study>_<cond>_s<seed>
    n_rep = int(os.environ.get("T4_REPLICAS", "2"))
    probe_timeout = float(os.environ.get("EXP1_PROBE_TIMEOUT", "300"))
    window = float(os.environ.get("T4_CRASH_WINDOW", "5.0"))
    if study == "precrash":
        window = float(os.environ.get("T4_PRECRASH_WINDOW", "18.0"))
    per_every = int(os.environ.get("T4_PERIODIC_EVERY", "1")) if spec.periodic else 0
    zombie_g = int(os.environ.get("T4_ZOMBIE_ROUNDS", "3")) if spec.zombie else 0
    os.environ["T4_PERIODIC_EVERY_EFFECTIVE"] = str(per_every)
    os.environ["T4_ZOMBIE_ROUNDS_EFFECTIVE"] = str(zombie_g)
    os.environ["T4_EARLY_EFFECTIVE"] = str(int(spec.early))
    gate = "0" if cond == "p1_gate_off" else "1"
    # The Flower server runs on this node through `bash -c ... apptainer exec`,
    # which passes APPTAINERENV_* into the container.
    os.environ["APPTAINERENV_T4_P1_GATE"] = gate
    os.environ["APPTAINERENV_EXP1_DIR"] = "/cluster_app/task3/exp1_source_failure"

    cfg = T4Config()
    workers = cfg.client_nodes
    nodes = [cfg.server_node, *workers]
    n_mig = len([x for x in os.environ.get("MIGRATION_ROUNDS", "").split(",") if x.strip()])
    delays = {f"robot_{cid:03d}:m{k}": L.crash_delay(S["crash_seed"], cid, k, window)
              for cid in range(cfg.num_clients) for k in range(n_mig)}
    plans = {f"robot_{cid:03d}": L.plan(S["path_seed"], cid, n_mig,
                                        cfg.home_node_for_client(cid), workers)
             for cid in range(cfg.num_clients)}
    n_right = sum(m["dst"] == m["guess"] for p in plans.values() for m in p)
    LOG.info("=" * 78)
    LOG.info("Task4 study=%s cond=%s seed=%d — coordinator=%s workers=%s robots=%d rounds=%d "
             "replicas=%d periodic_every=%d zombie_rounds=%d gate=%s; warm guess right %d/%d",
             study, cond, seed, cfg.server_node, [w.split(".")[0] for w in workers],
             cfg.num_clients, cfg.total_fl_rounds, n_rep if spec.replicas else 0, per_every,
             zombie_g, gate, n_right, cfg.num_clients * n_mig)
    LOG.info("=" * 78)

    os.makedirs(cfg.results_dir, exist_ok=True)
    with open(os.path.join(cfg.results_dir, "t4_meta.json"), "w") as f:
        json.dump({"study": study, "condition": cond, "seed": seed, "seeds": S,
                   "spec": spec.__dict__, "workers": workers, "coordinator": cfg.server_node,
                   "replicas": n_rep if spec.replicas else 0, "periodic_every": per_every,
                   "zombie_rounds": zombie_g, "p1_gate": gate, "crash_window_s": window,
                   "crash_delays": (delays if study in (*L.RANDOM_CRASH_STUDIES, "precrash")
                                    else {}),
                   "plans": plans,
                   "store_backend": (os.environ.get("T4_STORE_BACKEND")
                                     if spec.rendezvous == "store" else ""),
                   "num_clients": cfg.num_clients, "rounds": cfg.total_fl_rounds,
                   "migration_rounds": os.environ.get("MIGRATION_ROUNDS"),
                   "steps_per_round": os.environ.get("STEPS_PER_ROUND"),
                   "dht_nodes_per_host": os.environ.get("EXP1_DHT_NODES_PER_HOST"),
                   "dht_ksize": os.environ.get("EXP1_DHT_KSIZE"),
                   "dht_diverse": os.environ.get("T4_DHT_DIVERSE", "0"),
                   "started": time.time()}, f, indent=1)

    r = redis.Redis(host=cfg.redis_host, port=cfg.redis_port, decode_responses=True)
    r.flushall()
    r.set("t4_p1_gate", gate)            # read by task4_flower_server at start-up
    writer = L.EventWriter(cond, cfg.results_dir)

    dht = store = None
    if spec.rendezvous == "dht":
        dht = (FailoverDHT if study == "rvfail" else DHTClient)(os.environ["T4_DHT_HOSTS"])
        dht.wait_ready()
        k = int(os.environ.get("EXP1_DHT_KSIZE", "3"))
        dht.refresh(min(k, len(workers) * int(os.environ.get("EXP1_DHT_NODES_PER_HOST", "6")) - 1))
    elif spec.rendezvous == "store":
        store = make_store()
        LOG.info("[Store-RV] %s endpoints %s health %s", os.environ.get("T4_STORE_BACKEND"),
                 os.environ.get("T4_STORE_ENDPOINTS"), wait_ready(store, 1))

    if os.environ.get("EXP1_WARMUP", "1") == "1":
        warm_up(cfg, nodes)
    flower = launch_exp1_flower(cfg)
    time.sleep(15)
    failed_start = start_fleet(
        cfg, tag, r,
        launch=lambda node, cid: launch_exp1_robot(
            cfg, node, cid, tag, {"EXP1_RELAUNCH": "0", **t4_env(0)}, mux=False),
        dedupe=lambda node, cid: e1.kill_extra_workers(node, cid, tag, r),
        robot_timeout=float(os.environ.get("EXP1_ROBOT_START_TIMEOUT", "300")),
        # sshd on some nodes (n006, n027) drops bursts of launch sessions; 3
        # attempts came close to losing a whole run, so allow more (backoff 5 s x k)
        max_attempts=int(os.environ.get("T4_LAUNCH_ATTEMPTS", "6")),
        overall_timeout=max(900.0, float(os.environ.get("EXP1_FLEET_START_TIMEOUT", "600"))))

    mig_count: dict[str, int] = {}
    inflight: set[str] = set()
    lock = threading.Lock()

    def step(rid: str, k: int) -> dict:
        p = plans[rid]
        return p[k] if k < len(p) else p[-1]

    def next_guess(rid: str) -> str:
        with lock:
            k = mig_count.get(rid, 0)
        return step(rid, k)["guess"]

    precopies = (GuessPreCopies(cfg, float(os.environ.get("EXP1_PRECOPY_WAIT", "30")),
                                next_guess) if spec.precopy else None)
    periodic = (PeriodicCopies(cfg, n_rep, S["replica_seed"], cfg.results_dir)
                if spec.periodic else None)

    def count_of(rid: str) -> int:
        with lock:
            return mig_count.get(rid, 0)

    early = (EarlyReplicas(cfg, n_rep, S["replica_seed"], store or dht, tag, count_of)
             if spec.early else None)

    rv_fail = {"t": None}            # rvfail: when the rendezvous hosts were killed
    crash_at: dict = {}              # precrash: (robot, migration) -> unix time of its crash

    def handle(rid: str, info: dict, concurrency: int, before: bool = False) -> None:
        """One planned migration. before (precrash): the source crashes now, the
        migration has not started."""
        cid = int(rid.split("_")[1])
        t_handle = time.time()
        with lock:
            k = mig_count.get(rid, 0)
            mig_count[rid] = k + 1
        src = current_node(rid)
        st = step(rid, k)
        if src != st["src"]:
            LOG.warning("[%s] is on %s, the plan said %s", rid, src, st["src"])
        dst = st["dst"] if st["dst"] != src else next(n for n in workers if n != src)
        bundle = f"{cfg.checkpoint_base}/{apptainer_instance_name(cid)}/{rid}"
        reps = (L.replica_set(S["replica_seed"], cid, k, src, dst, workers, n_rep)
                if spec.replicas else [])
        ev = L.Event(robot_id=rid, cid=cid, migration_index=k, src=src, dst=dst,
                     nodes=reps, kill_point=study, src_bundle=bundle, dst_bundle=bundle,
                     # precrash: one directory per migration, so a copy cut short by
                     # the crash cannot destroy the older one
                     replica_dir=lambda n: (f"{cfg.checkpoint_base}/replicas/{rid}"
                                            + (f"/m{k}" if study == "precrash" else "")),
                     n_replicas=len(reps), exclude_dst=True, ns=tag,
                     fl_round=int(info.get("fl_round", 0)),
                     replay_entries_pre=int(info.get("replay_entries", -1)))
        ops = T4Ops(cfg, r, dht, store, ev, tag, probe_timeout, info.get("files"),
                    precopies, periodic, spec.zombie, early)
        delay = delays.get(f"{rid}:m{k}") if study in L.RANDOM_CRASH_STUDIES else None
        if study == "precrash" and not before:      # the same clock runs on
            if (rid, k) not in crash_at:
                LOG.error("[%s] migration #%d: no crash clock, crashing at once", rid, k)
            delay = max(0.0, crash_at.get((rid, k), 0.0) - time.time())
        kp = L.kill_point_for(cid, k) if study == "failpoint" else None
        crash = L.Crash(ops, delay)
        LOG.info("[%s] migration #%d round %s %s -> %s replicas=%s %s", rid, k,
                 info.get("fl_round"), src.split(".")[0], dst.split(".")[0],
                 [x.split(".")[0] for x in reps],
                 "CRASH BEFORE the migration" if before else
                 f"crash +{delay:.2f}s" if delay is not None else (kp or "no crash"))
        try:
            m = (L.run_crash_before(ev, spec, ops) if before else
                 L.run_migration(ev, spec, ops, crash, kp,
                                 {"train_step": info.get("train_step", -1),
                                  "replay_entries": info.get("replay_entries", -1)},
                                 use_older=study == "precrash"))
        except Exception as e:                           # noqa: BLE001
            import traceback
            LOG.error("[%s] migration failed in runner: %r\n%s", rid, e, traceback.format_exc())
            m = {"robot_id": rid, "src_node": src, "dst_node": dst, "kill_point": study,
                 "migration_index": k, "restore_error": f"runner exception: {e!r}"[:200]}
            try:
                ops.kill_source()
                ops.kill_dst()          # never two copies of one robot
                ops.clear_dir(dst, bundle)
                ops.launch(False)
                m["robot_back"] = int(ops.wait_probe() is not None)
            except Exception as e2:                      # noqa: BLE001
                LOG.error("[%s] cold fallback failed too: %r", rid, e2)
        update_node(rid, dst)
        if early is not None:
            with early.lock:
                est = early.state.get(rid)
            if est is not None and est["for_round"] == int(info.get("fl_round", 0)):
                est["done"].wait(30)
                m["early_ms"] = round(est["ms"], 1)
                m["early_mb"] = round(est["bytes"] / (1024 * 1024), 3)
        if precopies is not None:
            with precopies.lock:
                pst = precopies.state.get(rid)
            if pst is not None and pst["for_round"] == int(info.get("fl_round", 0)):
                pst["done"].wait(30)
                m["dst_guess"] = pst["dst"].split(".")[0]
                m["guess_right"] = int(pst["dst"] == dst)
                m["precopy_mb_sent"] = round(float(pst.get("bytes", 0)) / (1024 * 1024), 3)
                if pst["dst"] != dst:
                    ops.clear_dir(pst["dst"], bundle + ".pre")
        if study == "precrash":
            m["crash_before"] = int(before)
            m["crash_clock_s"] = round(delays[f"{rid}:m{k}"], 3)
        m.update(fl_round=int(info.get("fl_round", 0)), study=study, seed=seed,
                 checkpoint_mode=L.CHECKPOINT_MODE[cond], concurrency_level=concurrency,
                 success_rate_pre=float(info.get("success_rate", 0)),
                 eval_return_pre=float(info.get("eval_return_pre", 0)),
                 success_rate_post="", regression_pct="", fl_rounds_to_recover="")
        if study == "rvfail":
            # 0: rendezvous intact for the whole migration, 1: already down when
            # it started, 2: killed while it was in flight
            tf = rv_fail["t"]
            m["rv_down"] = 0 if tf is None else (1 if tf <= t_handle else 2)
        writer.write_event(m)
        LOG.info("[%s] done: crash %s (%s) restored=%s exact=%s stale=%s served_by=%s "
                 "downtime=%.1fs", rid, "IN FLIGHT" if m.get("crash_in_flight") else "none",
                 m.get("crash_phase"), m.get("restored"), m.get("state_exact"),
                 m.get("restored_stale"), m.get("served_by"),
                 float(m.get("downtime_ms", 0) or 0) / 1000)

    def run_handle(rid, info, n, before=False):
        try:
            handle(rid, info, n, before)
        finally:
            with lock:
                inflight.discard(rid)

    def crash_before(rid: str, k: int, info: dict) -> None:
        with lock:
            if rid in inflight or mig_count.get(rid, 0) != k:
                return                  # the migration started first: handle() crashes it
            inflight.add(rid)
            n = len(inflight)
        run_handle(rid, info, n, before=True)

    def crash_clock() -> None:
        """precrash: a robot starts the last round before a planned migration ->
        it crashes `delay` s later, wherever it is by then."""
        while True:
            try:
                for key in r.keys("t4_lastround:robot_*"):
                    raw = r.get(key)
                    r.delete(key)
                    if not raw:
                        continue
                    info = json.loads(raw)
                    rid, k = info["robot_id"], int(info["epoch"])
                    if count_of(rid) != k:
                        LOG.error("[%s] last-round report of epoch %d ignored", rid, k)
                        continue
                    delay = delays[f"{rid}:m{k}"]
                    crash_at[(rid, k)] = time.time() + delay
                    th = threading.Timer(delay, crash_before,
                                         (rid, k, dict(info, fl_round=info["for_round"])))
                    th.daemon = True
                    th.start()
            except Exception as e:                       # noqa: BLE001
                LOG.error("[CrashClock] %r", e)
            time.sleep(0.1)

    def monitor() -> None:
        LOG.info("[Monitor] watching migration requests (concurrent)")
        while True:
            try:
                for key in r.keys("migration_request:robot_*"):
                    raw = r.get(key)
                    if not raw:
                        continue
                    info = json.loads(raw)
                    rid = info["robot_id"]
                    with lock:
                        if rid in inflight:
                            continue
                        inflight.add(rid)
                        n = len(inflight)
                    r.delete(key)
                    threading.Thread(target=run_handle, args=(rid, info, n),
                                     daemon=True).start()
                if precopies is not None:
                    for key in r.keys("exp1_precopy:robot_*"):
                        raw = r.get(key)
                        r.delete(key)
                        if raw:
                            precopies.start(json.loads(raw))
                if early is not None:
                    for key in r.keys("t4_early:robot_*"):
                        raw = r.get(key)
                        r.delete(key)
                        if raw:
                            early.start(json.loads(raw))
                if periodic is not None:
                    for key in r.keys("t4_periodic:robot_*"):
                        raw = r.get(key)
                        r.delete(key)
                        if raw:
                            info = json.loads(raw)
                            with lock:
                                moving = info["robot_id"] in inflight
                            if not moving:          # a migrating robot's copy is moot
                                periodic.start(info)
            except Exception as e:                       # noqa: BLE001
                LOG.error("[Monitor] %r", e)
            time.sleep(0.5)

    def rv_injector() -> None:
        """After T4_RVFAIL_AFTER migrations (wave 1) are written and none is in
        flight, kill the rendezvous on the first T4_RVFAIL_HOSTS workers (2 of
        the 3 etcd members, 2 of the 4 DHT hosts). They stay down."""
        after = int(os.environ.get("T4_RVFAIL_AFTER", "") or cfg.num_clients)
        hosts = workers[:int(os.environ.get("T4_RVFAIL_HOSTS", "2"))]
        while writer.event_count < after:
            time.sleep(2)
        quiet = time.time() + float(os.environ.get("T4_RVFAIL_QUIET_S", "120"))
        while time.time() < quiet:          # prefer a moment with no migration in flight
            with lock:
                if not inflight:
                    break
            time.sleep(1)
        t = time.time()
        left = kill_rendezvous(hosts)
        rv_fail["t"] = t
        n_round = r.llen("task_logs")
        LOG.warning("[rvfail] rendezvous KILLED on %s after %d migrations (left running: %s)",
                    [h.split(".")[0] for h in hosts], writer.event_count, left)
        with open(os.path.join(cfg.results_dir, "rvfail.json"), "w") as f:
            json.dump({"killed_at": t, "hosts": hosts, "after_migrations": writer.event_count,
                       "task_logs_len": n_round, "left_running": left,
                       "kill_s": round(time.time() - t, 3)}, f, indent=1)

    if study == "rvfail":
        threading.Thread(target=rv_injector, daemon=True).start()
    if study == "precrash":
        threading.Thread(target=crash_clock, daemon=True).start()
    threading.Thread(target=monitor, daemon=True).start()
    threading.Thread(target=live_status_loop, args=(cfg, r, writer, 30), daemon=True).start()

    stall_s = float(os.environ.get("EXP1_STALL_TIMEOUT", "1800"))
    first_s = float(os.environ.get("EXP1_FIRST_ROUND_TIMEOUT", "600"))
    partial = os.path.join(cfg.results_dir, "task_logs.partial.csv")
    n_last, t_change, t_snap, stalled = 0, time.time(), 0.0, False
    try:
        if failed_start:
            LOG.error("FATAL [Launch] %d robot(s) never started (%s). Stopping.",
                      len(failed_start), ",".join(failed_start))
            stalled = True
        t_fleet = time.time()
        while not stalled:
            done = sum(1 for cid in range(cfg.num_clients)
                       if r.get(f"robot_done:robot_{cid:03d}"))
            if done >= cfg.num_clients:
                LOG.info("[Wait] all robots done.")
                break
            if flower.poll() is not None:
                LOG.info("[Wait] Flower exited rc=%s — FL complete.", flower.returncode)
                time.sleep(10)
                break
            n = r.llen("task_logs")
            if n == 0:
                if time.time() - t_fleet > first_s:
                    LOG.error("FATAL [Start] no FL round finished within %.0fs. Stopping.",
                              first_s)
                    stalled = True
                    break
            elif n != n_last:
                n_last, t_change = n, time.time()
            elif time.time() - t_change > stall_s:
                LOG.error("[Wait] FL STALLED for %.0fs. Stopping; results kept.", stall_s)
                stalled = True
                break
            if time.time() - t_snap > 60:
                snapshot_task_logs(r, partial)
                t_snap = time.time()
            time.sleep(15)
    finally:
        snapshot_task_logs(r, partial)
        terminate_all_tracked(hard_after=5.0)
        time.sleep(2)
        close_all_ssh_masters_fast()
        try:
            rows = []
            for x in r.lrange("task_logs", 0, -1):
                try:
                    rows.append(json.loads(x))
                except ValueError:
                    continue
            LOG.info("recovery columns filled for %d events", fill_recovery(writer.path, rows))
        except Exception as e:                           # noqa: BLE001
            LOG.warning("could not fill recovery columns: %r", e)
    LOG.info("Migration events: %d -> %s", writer.event_count, writer.path)
    return 1 if stalled else 0


if __name__ == "__main__":
    sys.exit(main())
