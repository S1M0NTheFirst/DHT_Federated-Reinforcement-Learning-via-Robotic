"""Task4 migration state machine, free of cluster I/O so it can be unit-tested
(test_task4_logic.py).

Task4 = the ICDCS re-run campaign on a new testbed: 1 coordinator + N worker
nodes (default 4), bundle replicas on workers only (r = 2, never the source,
the destination or the coordinator), destinations drawn at migration time
among the workers. One state machine covers every study:

  STUDY=random     the source crashes U(0, window) s after its save (task3
                   Exp5/Exp6 rule): the main experiment
  STUDY=failpoint  the source is killed at a protocol point (after_save,
                   mid_transfer, after_transfer; task3 Exp1 rule): a diagnostic
  STUDY=alive      no crash: real relocation, the source is stopped when the
                   migration completes (downtime / MTT study)
  STUDY=p1         the source is NOT stopped: it keeps training and submitting
                   updates for a few rounds (a zombie), with the aggregator's
                   at-most-once gate on or off
  STUDY=rvfail     as random, but after the first migration wave the
                   rendezvous services (DHT peers + etcd members) on 2 workers
                   are killed and stay down: who can still publish / resolve?
  STUDY=precrash   the source crashes U(0, T4_PRECRASH_WINDOW) s after the START
                   of the last round before its planned migration (one normal
                   round), so usually before the migration starts and often
                   before any copy of that round exists. No copy made for this
                   migration: the newest older copy the method can find, else
                   cold. The same rule for every method (run_crash_before).

Rules shared with task3 Exp5 (and kept identical so results are comparable):
a copy that reads from the source and had not completed when the source died
counts as failed; a dead source publishes nothing; the destination restores
whatever complete copy survives, otherwise it starts cold.

New in task4:
  - rendezvous "store": the same protocol as DHT-FRL, records in a replicated
    store (etcd / Redis with a replica) instead of the Kademlia overlay;
  - periodic copies: every T4_PERIODIC_EVERY rounds the worker writes its
    bundle after fit and the runner copies it to r workers; a destination with
    no complete fresh copy restores the newest periodic copy (stale, counted);
  - state_exact: the restored learner has the pre-migration train_step and
    replay size (the actor is overwritten by the next FedAvg round anyway).
"""
from __future__ import annotations

import json
import os
import random
import sys
import threading
from dataclasses import dataclass
from typing import Callable

HERE = os.path.dirname(os.path.abspath(__file__))
TASK3 = os.path.join(os.path.dirname(HERE), "task3")
for _p in (os.path.join(TASK3, "exp1_source_failure"),
           os.path.join(TASK3, "exp5_random_crash"),
           os.path.join(TASK3, "exp6_unknown_dst")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from exp1_logic import FILES, KILL_POINTS, Event, record_key   # noqa: E402
from exp5_logic import Exp5EventWriter, SourceCrash, crash_delay  # noqa: E402
from exp6_logic import plan as exp6_plan                          # noqa: E402

STUDIES = ("random", "failpoint", "alive", "p1", "rvfail", "precrash")


@dataclass(frozen=True)
class Spec4:
    rendezvous: str          # none | dht | store
    transport: str           # rsync | scp | none
    restore: bool            # carry state at all (False = cold restart)
    replicas: bool = False   # place r bundle copies on workers before publishing
    precopy: bool = False    # App-CR warm: pre-copy to a guessed node
    periodic: bool = False   # fall back to the newest periodic copy
    zombie: bool = False     # P1 study: the source keeps running after handoff
    early: int = 0           # early copies after each of the last n fits before a planned migration


CONDITIONS = {
    "dht_frl":      Spec4("dht", "rsync", True, replicas=True),
    "dht_warm":     Spec4("dht", "rsync", True, replicas=True, early=1),
    "dht_warm2":    Spec4("dht", "rsync", True, replicas=True, early=2),
    "store_rv":     Spec4("store", "rsync", True, replicas=True),
    "store_warm":   Spec4("store", "rsync", True, replicas=True, early=1),
    "periodic":     Spec4("none", "rsync", True, periodic=True),
    "dht_periodic": Spec4("dht", "rsync", True, replicas=True, periodic=True),
    "tcp_scp":      Spec4("none", "scp", True),
    "app_cold":     Spec4("none", "rsync", True),
    "app_warm":     Spec4("none", "rsync", True, precopy=True),
    "cold_restart": Spec4("none", "none", False),
    "p1_gate_on":   Spec4("dht", "rsync", True, replicas=True, zombie=True),
    "p1_gate_off":  Spec4("dht", "rsync", True, replicas=True, zombie=True),
}
CHECKPOINT_MODE = {
    "dht_warm": "dht_replicated+early", "dht_warm2": "dht_replicated+early2",
    "store_warm": "store_replicated+early",
    "dht_frl": "dht_replicated", "store_rv": "store_replicated",
    "periodic": "periodic+direct", "dht_periodic": "dht_replicated+periodic",
    "tcp_scp": "tcp", "app_cold": "app", "app_warm": "app_warm",
    "cold_restart": "none", "p1_gate_on": "dht_replicated",
    "p1_gate_off": "dht_replicated",
}
# Which conditions each study accepts (run.sh checks the same lists).
STUDY_CONDITIONS = {
    "random": ("dht_frl", "store_rv", "periodic", "dht_periodic", "tcp_scp",
               "app_cold", "app_warm", "cold_restart"),
    "failpoint": ("dht_frl", "store_rv", "periodic", "dht_periodic", "tcp_scp",
                  "app_cold", "app_warm", "cold_restart"),
    "alive": ("dht_frl", "store_rv", "periodic", "tcp_scp", "app_cold", "app_warm"),
    "p1": ("p1_gate_on", "p1_gate_off"),
    "rvfail": ("dht_frl", "store_rv", "periodic", "dht_periodic", "tcp_scp",
               "app_cold", "app_warm", "cold_restart"),
}
for _s in ("random", "failpoint", "alive", "rvfail"):
    STUDY_CONDITIONS[_s] += ("dht_warm", "dht_warm2", "store_warm")
STUDY_CONDITIONS["precrash"] = ("dht_warm", "dht_warm2", "store_rv", "store_warm", "periodic",
                                "dht_periodic", "tcp_scp", "app_cold", "app_warm", "cold_restart")
# Studies whose sources crash at the random U(0, window) delays.
RANDOM_CRASH_STUDIES = ("random", "rvfail")


# --------------------------------------------------------------------------- #
# Seeds and per-event draws. Everything depends only on (seed, robot,          #
# migration), so every condition of one seed sees the same crashes, paths,     #
# guesses and replica sets.                                                    #
# --------------------------------------------------------------------------- #
def seeds_for(seed: int) -> dict:
    """seed 0 reuses task3's crash delays (Exp5 seed 5); the path seed is Exp6's
    (6), but paths differ from Exp6 because the worker set differs."""
    return {"run_seed": seed, "crash_seed": 5 + 100 * seed, "path_seed": 6 + 100 * seed,
            "replica_seed": 7 + 100 * seed}


def plan(path_seed: int, cid: int, n_migrations: int, home: str,
         workers: list[str]) -> list[dict]:
    """Each migration of robot `cid`: src, destination drawn among the other
    workers at migration time, App-CR warm's independent guess (task3 Exp6,
    generalized to any number of workers)."""
    return exp6_plan(path_seed, cid, n_migrations, home, workers)


def replica_set(seed: int, cid: int, migration_index: int, src: str, dst: str,
                workers: list[str], r: int) -> list[str]:
    """r workers that are neither the source nor the destination; drawn per
    event so replica load spreads when there are more than r candidates."""
    cands = sorted(w for w in workers if w not in (src, dst))
    rng = random.Random(f"t4:rep:{seed}:{cid}:{migration_index}")
    rng.shuffle(cands)
    return cands[:max(0, r)]


def periodic_set(seed: int, cid: int, fl_round: int, current: str,
                 workers: list[str], r: int) -> list[str]:
    """r workers other than the robot's current node for one periodic copy.
    Stable across rounds while the robot stays put (incremental rsync reuses
    the previous copy), redrawn when it moves."""
    cands = sorted(w for w in workers if w != current)
    rng = random.Random(f"t4:per:{seed}:{cid}:{current}")
    rng.shuffle(cands)
    return cands[:max(0, r)]


def early_set(seed: int, cid: int, migration_index: int, current: str,
              workers: list[str], r: int) -> list[str]:
    """dht_warm: r workers for the early copies. The destination is not known
    yet, so it is not excluded (nor looked up): only the robot's own node is."""
    cands = sorted(w for w in workers if w != current)
    random.Random(f"t4:early:{seed}:{cid}:{migration_index}").shuffle(cands)
    return cands[:max(0, r)]


def kill_point_for(cid: int, migration_index: int, points=KILL_POINTS) -> str:
    return points[(cid + migration_index) % len(points)]


# --------------------------------------------------------------------------- #
# The crash.                                                                   #
# --------------------------------------------------------------------------- #
class Crash(SourceCrash):
    """task3's SourceCrash plus a manual trigger (fail points) and a no-crash
    mode (delay None: only the normal stop at the end of the migration)."""

    def start(self) -> None:
        if self.delay_s is not None:
            super().start()

    def fire(self) -> None:
        """Kill the source now, counted as a crash (fail-point studies)."""
        self._fire(by_timer=True)


# --------------------------------------------------------------------------- #
# One migration.                                                               #
# --------------------------------------------------------------------------- #
def new_row(ev: Event, kill_point: str | None, delay_s: float | None, pre_state: dict) -> dict:
    return {
        "robot_id": ev.robot_id, "src_node": ev.src, "dst_node": ev.dst,
        "kill_point": kill_point or ("random" if delay_s is not None else "none"),
        "migration_index": ev.migration_index,
        "fault_injected": int(kill_point is not None or delay_s is not None),
        "replicas_placed": 0, "replica_nodes": "", "replicate_ms": 0.0,
        "dht_put_ms": 0.0, "dht_get_ms": 0.0, "dht_found": -1,
        "fetch_complete": 0, "files_from_src": 0, "files_from_replica": 0,
        "fetch_attempts": 0, "served_by": "none", "retry_count": 0,
        "network_bytes_transferred": 0, "checkpoint_size_mb": 0.0,
        "kill_at_ms": -1.0, "kill_ms": -1.0, "kill_ok": -1, "restored": 0,
        "restore_error": "", "robot_back": 0,
        "restored_stale": 0, "stale_rounds": "", "stale_replay_entries": "",
        "precopy_ok": "", "precopy_ms": "", "precopy_round": "",
        "background_bandwidth_mb": "", "replay_entries_pre": ev.replay_entries_pre,
        "crash_delay_s": delay_s if delay_s is not None else "",
        "crash_in_flight": 0, "crash_phase": "", "published": "",
        "periodic_fetch_ms": "", "periodic_round": "", "periodic_node": "",
        "train_step_pre": pre_state.get("train_step", ""), "train_step_post": "",
        "state_exact": 0, "early_ok": "", "early_found": "", "delta_mb": "",
    }


def relaunch(ops, out: dict, restore: bool) -> tuple[float, float]:
    """Start the robot on the destination (one retry) and read its restore probe
    into `out`. Returns (last launch, robot back) on ops.now's clock."""
    now = ops.now
    probe = None
    t_launch = now()
    for _ in range(2):
        t_launch = now()
        ops.launch(restore)
        probe = ops.wait_probe()
        if probe is not None:
            break
        out["retry_count"] += 1
        ops.kill_dst()
    t_back = now()
    out["transfer_to_restore_ms"] = (t_back - t_launch) * 1000
    if probe is not None:
        out["robot_back"] = 1
        out["restored"] = int(probe.get("restored", 0))
        out["restore_error"] = str(probe.get("restore_error", ""))[:200]
        out["policy_load_ms"] = probe.get("policy_load_ms", 0)
        out["policy_action_mse"] = probe.get("policy_action_mse", -1)
        out["policy_weight_l2"] = probe.get("policy_weight_l2", -1)
        out["replay_buffer_entries_restored"] = probe.get("replay_entries_post", 0)
        out["train_step_post"] = probe.get("train_step_post", "")
        try:
            out["steps_lost"] = int(out["train_step_pre"]) - int(out["train_step_post"])
        except (TypeError, ValueError):
            pass
    else:
        out["restore_error"] = "relaunched worker never reported"
    return t_launch, t_back


def run_crash_before(ev: Event, spec: Spec4, ops) -> dict:
    """precrash: the source dies NOW, before its planned migration started, so
    nothing was saved, copied or published for the migration itself. Rules (the
    same for every method): only copies complete before the crash count; the
    destination restores the newest one the method can find, else it starts
    cold; the source's own storage is lost. State lost is counted from the last
    fit the source completed (the unfinished round is lost for every method)."""
    now = ops.now
    out = new_row(ev, "precrash", None, {})
    out["crash_before"], out["crash_in_flight"] = 1, 0
    t0 = now()
    pre = ops.precopy_at_crash() if spec.precopy else None      # before the kill
    out["kill_ok"] = int(bool(ops.kill_source()))
    out["kill_ms"] = out["kill_at_ms"] = (now() - t0) * 1000
    pre_state = ops.progress()
    out["train_step_pre"] = pre_state.get("train_step", "")
    out["replay_entries_pre"] = pre_state.get("replay_entries", -1)
    out["crash_phase"] = ("before:trained" if pre_state.get("round") == ev.fl_round - 1
                          else "before:training")

    t_fetch, found = now(), None
    ops.clear_dir(ev.dst, ev.dst_bundle)
    if spec.precopy:
        out["precopy_ok"] = int(bool(pre))
        if pre and ops.promote_dir(ev.dst, pre["dir"], ev.dst_bundle):
            found = dict(pre, by="precopy")
            out["precopy_round"] = pre.get("round", "")
    if not found and spec.periodic:
        t = now()
        per = ops.periodic_fetch()
        out["periodic_fetch_ms"] = round((now() - t) * 1000, 3)
        if per.get("ok"):
            found = dict(per, by="periodic")
            out["periodic_round"] = per.get("round", "")
            out["periodic_node"] = str(per.get("node", "")).split(".")[0]
    if not found and spec.restore and spec.rendezvous != "none":
        old = ops.recorded_fetch(older_keys(ev, spec, own_early=True))
        if old.get("ok"):
            found = dict(old, by=old["what"])
        out["dht_found"] = int(bool(old.get("found")))
        out["dht_get_ms"] = float(old.get("ms", 0.0))
    if found:
        out["served_by"] = found["by"]
    else:
        ops.clear_dir(ev.dst, ev.dst_bundle)
    out["dump_to_transfer_ms"] = (now() - t_fetch) * 1000

    _, t_back = relaunch(ops, out, bool(found))
    if spec.precopy:
        ops.clear_dir(ev.dst, ev.dst_bundle + ".pre")
    out["state_exact"] = int(state_exact(out, pre_state))
    out["restored_stale"] = int(out["restored"] == 1 and not out["state_exact"])
    out["downtime_ms"] = out["total_MTT_ms"] = out["total_recovery_ms"] = (t_back - t0) * 1000
    return out


def older_keys(ev: Event, spec: Spec4, own_early: bool = False) -> list[tuple[str, str]]:
    """(record key, name) of every copy a record can point to, newest first:
    this migration's early copy, then the copies of the earlier migrations."""
    keys = []
    if own_early and spec.early:
        keys.append((record_key(ev.robot_id, ev.migration_index, ev.ns) + ":early", "early"))
    for j in range(ev.migration_index - 1, -1, -1):
        k = record_key(ev.robot_id, j, ev.ns)
        keys.append((k, "older"))
        if spec.early:
            keys.append((k + ":early", "older"))
    return keys


def run_migration(ev: Event, spec: Spec4, ops, crash: Crash,
                  kill_point: str | None = None, pre_state: dict | None = None,
                  use_older: bool = False) -> dict:
    """ev: exp1_logic.Event whose `nodes` are the replica candidates IN ORDER
    (the runner passes replica_set(...)); ops: the cluster actions (task4_runner
    .T4Ops, or the test fakes). kill_point: None (random / alive / p1) or one of
    KILL_POINTS. pre_state: {"train_step", "replay_entries"} of the bundle the
    source saved, for state_exact. Returns the migration_events.csv row."""
    now = ops.now
    pre_state = pre_state or {}
    out = new_row(ev, kill_point, crash.delay_s, pre_state)
    t0 = now()
    ops.wait_saved()
    t_saved = now()
    out["trigger_to_dump_ms"] = (t_saved - t0) * 1000

    phase = {"now": "saved"}
    crash.on_crash = lambda: phase["now"]
    crash.start()

    def from_source(step: Callable[[], bool]) -> bool:
        """A step that reads from the source: fails if the source is dead when
        it starts, or dies before it completes."""
        if crash.dead():
            return False
        ok = step()
        return ok and not crash.died_by(now())

    src_loc = {"node": ev.src, "path": ev.src_bundle, "role": "src"}
    sizes: dict = {}
    key = record_key(ev.robot_id, ev.migration_index, ev.ns)
    if spec.restore:
        sizes = ops.stat_files(ev.src, ev.src_bundle)
        out["checkpoint_size_mb"] = round(sum(sizes.values()) / (1024 * 1024), 3)

    # ---- Save -> Replicate -> Publish (DHT-FRL and Store-RV) ----------------
    if spec.rendezvous != "none":
        locs = [src_loc]
        if spec.replicas and ev.n_replicas > 0:
            phase["now"] = "replicate"
            t = now()
            # The r copies run in parallel (each replica host pulls from the
            # source at once), so the window before Publish is one copy, not r.
            targets = ev.nodes[:ev.n_replicas]
            ok_by: dict = {}
            # dht_warm: the early copies are the replicas; only what changed
            # since then crosses the network. The early copy itself is never
            # written, so a crash in here cannot damage it.
            early = ops.early_status() if spec.early else None
            early_nodes = early["nodes"] if early else []
            delta: list = []
            if spec.early:
                out["early_ok"] = len(early_nodes)
                targets = (early_nodes + [n for n in targets if n not in early_nodes]
                           )[:ev.n_replicas]

            def place(n: str) -> None:
                path = ev.replica_dir(n)
                if n in early_nodes:
                    def sync() -> bool:
                        ok, nbytes = ops.sync_replica(ev.src, ev.src_bundle, n,
                                                      early["dir"], path)
                        delta.append(nbytes)
                        return ok
                    ok_by[n] = from_source(sync)
                else:
                    ok_by[n] = from_source(
                        lambda: ops.copy_dir(ev.src, ev.src_bundle, n, path))
                    if spec.early:
                        delta.append(sum(sizes.values()))

            ths = [threading.Thread(target=place, args=(n,), daemon=True) for n in targets]
            for th in ths:
                th.start()
            for th in ths:
                th.join()
            placed = []
            for n in targets:                        # record order = draw order
                path = ev.replica_dir(n)
                if ok_by.get(n):
                    locs.append({"node": n, "path": path, "role": "replica"})
                    placed.append(n)
                else:
                    ops.clear_dir(n, path)          # a partial replica is no copy
            out["replicate_ms"] = (now() - t) * 1000
            out["replicas_placed"] = len(placed)
            if spec.early:
                out["delta_mb"] = round(sum(delta) / (1024 * 1024), 3)
            out["replica_nodes"] = "+".join(x.split(".")[0] for x in placed)
        phase["now"] = "publish"
        if crash.dead():
            out["published"] = 0                    # a dead source publishes nothing
        else:
            put = ops.rv_put(key, json.dumps({"files": sizes, "locs": locs}), ev.src)
            out["dht_put_ms"] = float(put.get("ms", 0.0))
            out["published"] = int(bool(put.get("ok", 1)))

    if kill_point == "after_save":
        crash.fire()

    # ---- App-CR warm: the background pre-copy (if right) seeds a staging dir --
    pre = ops.precopy_status() if spec.precopy else None
    if spec.precopy:
        out["precopy_ok"] = int(bool(pre and pre.get("ok")))
        if pre:
            out["precopy_ms"] = round(float(pre.get("ms", 0.0)), 3)
            out["precopy_round"] = pre.get("round", "")
            out["background_bandwidth_mb"] = round(
                float(pre.get("bytes", 0)) / (1024 * 1024), 3)
    use_pre = bool(pre and pre.get("ok"))
    fetch_dir = ev.dst_bundle + ".new" if use_pre else ev.dst_bundle

    # ---- Resolve + Pull -------------------------------------------------------
    complete, stale, per = False, False, None
    t_fetch = now()
    if spec.restore:
        if use_pre and not ops.seed_dir(ev.dst, pre["dir"], fetch_dir):
            use_pre, fetch_dir = False, ev.dst_bundle
        fetch_locs, expect = [src_loc], dict(sizes)
        if spec.rendezvous != "none":
            phase["now"] = "resolve"
            got = ops.rv_get(key, ev.dst)
            out["dht_get_ms"] = float(got.get("ms", 0.0))
            out["dht_found"] = int(bool(got.get("ok")))
            if got.get("ok"):
                rec = json.loads(got["value"])
                fetch_locs = rec["locs"]
                expect = rec.get("files") or expect
                if spec.early:          # a replica already on the destination first
                    fetch_locs = sorted(fetch_locs, key=lambda loc: loc["node"] != ev.dst)
        served, failed = [], set()
        for i, name in enumerate(FILES):
            phase["now"] = f"transfer:{name}"
            ok = False
            for j, loc in enumerate(fetch_locs):
                if j in failed:
                    continue
                out["fetch_attempts"] += 1

                def copy(loc=loc, name=name):
                    return ops.copy_file(loc["node"], f"{loc['path']}/{name}", ev.dst,
                                         f"{fetch_dir}/{name}", expect.get(name),
                                         spec.transport)
                got_it = from_source(copy) if loc.get("role", "src") == "src" else copy()
                if got_it:
                    served.append(loc.get("role", "src"))
                    out["network_bytes_transferred"] += int(expect.get(name, 0))
                    ok = True
                    break
                failed.add(j)
            if not ok:
                break
            if i == 0 and kill_point == "mid_transfer":
                crash.fire()
        complete = len(served) == len(FILES)
        if use_pre:
            if complete:
                complete = ops.promote_dir(ev.dst, fetch_dir, ev.dst_bundle)
            elif ops.promote_dir(ev.dst, pre["dir"], ev.dst_bundle):
                stale = True
        out["files_from_src"] = served.count("src")
        out["files_from_replica"] = served.count("replica")
        out["served_by"] = "+".join(sorted(set(served))) if served else "none"
        if stale:
            out["served_by"] = "precopy"
        # ---- Periodic fallback: no fresh copy -> newest periodic copy --------
        if not complete and not stale and spec.periodic:
            phase["now"] = "periodic_fetch"
            ops.clear_dir(ev.dst, ev.dst_bundle)
            t = now()
            per = ops.periodic_fetch()
            out["periodic_fetch_ms"] = round((now() - t) * 1000, 3)
            if per and per.get("ok"):
                stale = True
                out["served_by"] = "periodic"
                out["periodic_round"] = per.get("round", "")
                out["periodic_node"] = str(per.get("node", "")).split(".")[0]
        # ---- dht_warm fallback: resolve + pull the early copy -----------------
        if not complete and spec.early:
            phase["now"] = "early_fetch"
            ops.clear_dir(ev.dst, ev.dst_bundle)
            per = ops.early_fetch(key + ":early")
            out["early_found"] = int(bool(per.get("found")))
            if per.get("ok"):
                stale = True
                out["served_by"] = "early"
        # ---- precrash study: copies of earlier migrations, as run_crash_before
        if use_older and not complete and not stale and spec.rendezvous != "none":
            phase["now"] = "older_fetch"
            ops.clear_dir(ev.dst, ev.dst_bundle)
            per = ops.recorded_fetch(older_keys(ev, spec))
            if per.get("ok"):
                stale = True
                out["served_by"] = "older"
        out["fetch_complete"] = int(complete)
    out["dump_to_transfer_ms"] = (now() - t_fetch) * 1000

    if kill_point == "after_transfer":
        crash.fire()
    phase["now"] = "done"
    crash.stop()            # the crash, or the normal stop of the source
    hit = crash.dead() and crash.phase != "done"
    out["crash_in_flight"] = int(hit)
    out["crash_phase"] = crash.phase if hit else "after_migration"
    out["kill_ms"] = crash.kill_ms
    out["kill_ok"] = crash.ok
    out["kill_at_ms"] = ((crash.t_kill_end - t0) * 1000
                         if crash.t_kill_end is not None else -1.0)
    restore = spec.restore and (complete or stale)
    if not restore:
        ops.clear_dir(ev.dst, ev.dst_bundle)

    # ---- Relaunch on the destination ---------------------------------------
    _, t_back = relaunch(ops, out, restore)
    src_info = pre if out["served_by"] == "precopy" else per
    if stale and out["restored"] == 1 and src_info:
        out["restored_stale"] = 1
        if src_info.get("round") not in (None, "") and ev.fl_round:
            out["stale_rounds"] = ev.fl_round - int(src_info["round"])
        if ev.replay_entries_pre >= 0 and int(src_info.get("replay_entries", -1)) >= 0:
            out["stale_replay_entries"] = ev.replay_entries_pre - int(src_info["replay_entries"])
    out["state_exact"] = int(state_exact(out, pre_state))
    if spec.precopy:
        ops.clear_dir(ev.dst, ev.dst_bundle + ".new")
        ops.clear_dir(ev.dst, ev.dst_bundle + ".pre")
    out["downtime_ms"] = (t_back - t_saved) * 1000
    out["total_MTT_ms"] = (t_back - t0) * 1000
    out["total_recovery_ms"] = out["downtime_ms"]
    return out


def state_exact(row: dict, pre_state: dict) -> bool:
    """The restored learner holds exactly the un-federated state the source had
    at the migration: same SAC train_step and replay size. (The actor is
    replaced by the global policy at the robot's next FedAvg round, so a
    periodic copy taken after the last fit is exact in this sense.)"""
    if int(row.get("restored") or 0) != 1:
        return False
    try:
        ts_ok = int(row["train_step_post"]) == int(pre_state["train_step"])
    except (KeyError, TypeError, ValueError):
        ts_ok = False
    try:
        rb_ok = int(row["replay_buffer_entries_restored"]) == int(row["replay_entries_pre"])
    except (KeyError, TypeError, ValueError):
        rb_ok = False
    return ts_ok and rb_ok


class EventWriter(Exp5EventWriter):
    """task3 Exp5 columns + task4 columns."""
    FIELDNAMES = Exp5EventWriter.FIELDNAMES + [
        "study", "seed", "replica_nodes", "dst_guess", "guess_right",
        "precopy_mb_sent", "periodic_fetch_ms", "periodic_round", "periodic_node",
        "train_step_pre", "train_step_post", "state_exact", "rv_down",
        "early_ok", "early_found", "early_ms", "early_mb", "delta_mb",
        "crash_before", "crash_clock_s", "steps_lost"]
