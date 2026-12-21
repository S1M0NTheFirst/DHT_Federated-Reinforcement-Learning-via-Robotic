"""Exp5 migration state machine, free of cluster I/O so it can be unit-tested
(test_exp5_logic.py).

Exp5 = Exp1's source-failure study with the source dying at a RANDOM moment
instead of at a protocol point. Exp1 killed the source at three points of the
hand-off (after save / mid-transfer / after transfer); for DHT-FRL its
after_save kill came only once it had replicated and published the bundle, so
DHT-FRL was never killed while it was still exposed. Here, at every migration
the source crashes `delay_s` after its bundle is saved, with the same delay in
every condition (crash_delay), and whatever had not finished at that moment
fails, by the same rule for every condition:

  - a copy that reads from the source (DHT-FRL's replica placement, the
    transfer to the destination, App-CR warm's final sync) and had not
    completed when the source died counts as failed (a crashed host aborts its
    transfers); its partial output is discarded;
  - a step the source itself performs (DHT-FRL's Publish) cannot start after
    it died. Publish is the design's point of no dependence: a source that
    dies before it loses the bundle, exactly like a point-to-point transfer.

The destination then restores whatever complete copy survives, exactly as in
Exp1: DHT-FRL from any published copy, App-CR from the source, App-CR warm
falls back to its older pre-copy, cold restart never restores. A migration
that finished before the crash time ends normally (the source is stopped).
"""
from __future__ import annotations

import json
import random
import threading
from typing import Callable

from exp1_logic import (CHECKPOINT_MODE, CONDITIONS, FILES, EventWriter, Spec,
                        record_key, replica_nodes)

# Central-relay ablation (Exp5 only). The source copies its bundle to a central
# relay, the coordinator node, and records it in the coordinator's Redis; the
# destination looks the record up there and fetches the bundle from the relay
# only. It is DHT-FRL's copy off the source (r=1, on the same coordinator node)
# with a central index and store in place of the overlay, so it isolates what
# the overlay adds under a random crash. dht=True here means "publish and
# resolve a record"; the runner backs it with Redis (exp5_runner.RelayOps).
RELAY_CONDITIONS = {"relay"}
EXP5_CONDITIONS = {**CONDITIONS,
                   "relay": Spec(dht=True, transport="rsync", restore=True, replicas=True)}
EXP5_CHECKPOINT_MODE = {**CHECKPOINT_MODE, "relay": "central_relay"}


def crash_delay(seed: int, cid: int, migration_index: int, window_s: float) -> float:
    """Seconds after the save at which this migration's source dies. Depends
    only on (seed, robot, migration), so every condition gets the same one."""
    rng = random.Random(f"exp5:{seed}:{cid}:{migration_index}")
    return round(rng.uniform(0.0, window_s), 3)


class SourceCrash:
    """Kills the source `delay_s` after start() (the random crash), or when
    the migration ends first (the normal stop of the source). Exactly one
    kill; `t_crash` is when the source died, set only by the random crash."""

    def __init__(self, ops, delay_s: float, on_crash: Callable[[], str] = lambda: ""):
        self.ops, self.delay_s, self.on_crash = ops, delay_s, on_crash
        self._lock = threading.Lock()
        self._fired = False
        self.done = threading.Event()
        self.t_crash = None          # ops.now() of the random crash (None = none)
        self.phase = ""              # what the migration was doing at the crash
        self.kill_ms = -1.0
        self.ok = -1
        self.t_kill_end = None
        self._timer = None

    def start(self) -> None:
        self._timer = threading.Timer(self.delay_s, self._fire, kwargs={"by_timer": True})
        self._timer.daemon = True
        self._timer.start()

    def _fire(self, by_timer: bool) -> None:
        with self._lock:
            if self._fired:
                return
            self._fired = True
            if by_timer:
                self.t_crash = self.ops.now()
                self.phase = self.on_crash()
        t = self.ops.now()
        try:
            self.ok = int(bool(self.ops.kill_source()))
        finally:
            self.t_kill_end = self.ops.now()
            self.kill_ms = (self.t_kill_end - t) * 1000
            self.done.set()

    def stop(self) -> None:
        """End of the migration: stop the source unless the crash already did,
        and wait until it is gone (never two copies of a robot)."""
        if self._timer is not None:
            self._timer.cancel()
        self._fire(by_timer=False)
        self.done.wait()

    def dead(self) -> bool:
        return self.t_crash is not None

    def died_by(self, t: float) -> bool:
        return self.t_crash is not None and self.t_crash <= t


def run_migration(ev, spec, ops, delay_s: float, relay: bool = False) -> dict:
    """One migration with a random source crash. `ev` is an exp1_logic.Event,
    `spec` an exp1_logic.Spec. relay=True: the central-relay ablation (the
    copy goes to ev.nodes[0], the coordinator, and the record lists only that
    copy). Returns the migration_events.csv row."""
    now = ops.now
    out: dict = {
        "robot_id": ev.robot_id, "src_node": ev.src, "dst_node": ev.dst,
        "kill_point": "random", "migration_index": ev.migration_index,
        "fault_injected": 1, "replicas_placed": 0, "replicate_ms": 0.0,
        "dht_put_ms": 0.0, "dht_get_ms": 0.0, "dht_found": -1,
        "fetch_complete": 0, "files_from_src": 0, "files_from_replica": 0,
        "fetch_attempts": 0, "served_by": "none", "retry_count": 0,
        "network_bytes_transferred": 0, "checkpoint_size_mb": 0.0,
        "kill_at_ms": -1.0, "kill_ms": -1.0, "kill_ok": -1, "restored": 0,
        "restore_error": "", "robot_back": 0,
        "restored_stale": 0, "stale_rounds": "", "stale_replay_entries": "",
        "precopy_ok": "", "precopy_ms": "", "precopy_round": "",
        "background_bandwidth_mb": "", "replay_entries_pre": ev.replay_entries_pre,
        "crash_delay_s": delay_s, "crash_in_flight": 0, "crash_phase": "",
        "published": "",
    }
    t0 = now()
    ops.wait_saved()
    t_saved = now()
    out["trigger_to_dump_ms"] = (t_saved - t0) * 1000

    phase = {"now": "saved"}
    crash = SourceCrash(ops, delay_s, on_crash=lambda: phase["now"])
    crash.start()

    def from_source(step: Callable[[], bool]) -> bool:
        """A step that reads from the source: fails if the source is dead when
        it starts, or dies before it completes."""
        if crash.dead():
            return False
        ok = step()
        t_end = now()
        return ok and not crash.died_by(t_end)

    src_loc = {"node": ev.src, "path": ev.src_bundle, "role": "src"}
    sizes: dict = {}
    key = record_key(ev.robot_id, ev.migration_index, ev.ns)
    if spec.restore:
        sizes = ops.stat_files(ev.src, ev.src_bundle)
        out["checkpoint_size_mb"] = round(sum(sizes.values()) / (1024 * 1024), 3)

    if spec.dht:
        locs = [] if relay else [src_loc]
        if spec.replicas and ev.n_replicas > 0:
            phase["now"] = "replicate"
            t = now()
            targets = ev.nodes[:1] if relay else replica_nodes(
                ev.src, ev.dst, ev.nodes, ev.n_replicas, ev.exclude_dst)
            for n in targets:
                path = ev.replica_dir(n)
                if from_source(lambda: ops.copy_dir(ev.src, ev.src_bundle, n, path)):
                    locs.append({"node": n, "path": path, "role": "replica"})
                else:
                    ops.clear_dir(n, path)          # a partial replica is no copy
            out["replicate_ms"] = (now() - t) * 1000
            out["replicas_placed"] = sum(loc["role"] == "replica" for loc in locs)
        if not locs:
            # relay copy failed while the source lives (network): the record
            # names the source, as DHT-FRL's always does
            locs = [src_loc]
        phase["now"] = "publish"
        if crash.dead():
            out["published"] = 0                    # a dead source publishes nothing
        else:
            put = ops.dht_put(key, json.dumps({"files": sizes, "locs": locs}), ev.src)
            out["dht_put_ms"] = float(put.get("ms", 0.0))
            out["published"] = int(bool(put.get("ok", 1)))

    # app_warm: the background pre-copy (if it finished) seeds a staging dir.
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

    complete = False
    stale = False
    t_fetch = now()
    if spec.restore:
        if use_pre and not ops.seed_dir(ev.dst, pre["dir"], fetch_dir):
            use_pre, fetch_dir = False, ev.dst_bundle
        fetch_locs, expect = [src_loc], dict(sizes)
        if spec.dht:
            got = ops.dht_get(key, ev.dst)
            out["dht_get_ms"] = float(got.get("ms", 0.0))
            out["dht_found"] = int(bool(got.get("ok")))
            if got.get("ok"):
                rec = json.loads(got["value"])
                fetch_locs = rec["locs"]
                expect = rec.get("files") or expect
        served, failed = [], set()
        for name in FILES:
            phase["now"] = f"transfer:{name}"
            ok = False
            for j, loc in enumerate(fetch_locs):
                if j in failed:
                    continue
                out["fetch_attempts"] += 1

                def copy(loc=loc):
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
        complete = len(served) == len(FILES)
        if use_pre:
            if complete:
                complete = ops.promote_dir(ev.dst, fetch_dir, ev.dst_bundle)
            elif ops.promote_dir(ev.dst, pre["dir"], ev.dst_bundle):
                stale = True
        out["fetch_complete"] = int(complete)
        out["files_from_src"] = served.count("src")
        out["files_from_replica"] = served.count("replica")
        out["served_by"] = "+".join(sorted(set(served))) if served else "none"
        if stale:
            out["served_by"] = "precopy"
    out["dump_to_transfer_ms"] = (now() - t_fetch) * 1000

    phase["now"] = "done"
    crash.stop()            # the random crash, or the normal stop of the source
    hit = crash.dead() and crash.phase != "done"
    out["crash_in_flight"] = int(hit)
    out["crash_phase"] = crash.phase if hit else "after_migration"
    out["kill_ms"] = crash.kill_ms
    out["kill_ok"] = crash.ok
    out["kill_at_ms"] = (crash.t_kill_end - t0) * 1000
    restore = spec.restore and (complete or stale)
    if not restore:
        ops.clear_dir(ev.dst, ev.dst_bundle)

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
    else:
        out["restore_error"] = "relaunched worker never reported"
    if stale and out["restored"] == 1:
        out["restored_stale"] = 1
        if pre.get("round") not in (None, "") and ev.fl_round:
            out["stale_rounds"] = ev.fl_round - int(pre["round"])
        if ev.replay_entries_pre >= 0 and pre.get("replay_entries", -1) >= 0:
            out["stale_replay_entries"] = ev.replay_entries_pre - int(pre["replay_entries"])
    if spec.precopy:
        ops.clear_dir(ev.dst, ev.dst_bundle + ".new")
        ops.clear_dir(ev.dst, ev.dst_bundle + ".pre")
    out["downtime_ms"] = (t_back - t_saved) * 1000
    out["total_MTT_ms"] = (t_back - t0) * 1000
    out["total_recovery_ms"] = out["downtime_ms"]
    return out


class Exp5EventWriter(EventWriter):
    """Exp1's migration_events.csv columns + the random-crash columns."""
    FIELDNAMES = EventWriter.FIELDNAMES + [
        "crash_delay_s", "crash_in_flight", "crash_phase", "published"]
