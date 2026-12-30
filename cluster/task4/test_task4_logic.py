"""Unit tests for task4_logic with fake cluster operations that take real
(short) time, so a random crash can land in the middle of a step.

    python3 cluster/task4/test_task4_logic.py
"""
import os
import sys
import threading
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from task4_logic import (CONDITIONS, FILES, Crash, Event, kill_point_for,  # noqa: E402
                         early_set, periodic_set, plan, record_key, replica_set,
                         run_migration, seeds_for)

A, B, C, D = "w1", "w2", "w3", "w4"         # src, dst, two replica workers
WORKERS = [A, B, C, D]
BUNDLE = "/tmp/swiftbot_t4_x/inst/robot_001"
REPLICA = "/tmp/swiftbot_t4_x/replicas/robot_001"
EARLY_DIR = "/tmp/swiftbot_t4_x/early/robot_001"
PER_DIR = "/tmp/swiftbot_t4_x/periodic/robot_001"
COPY_DIR_S = 0.10        # one replica placement
COPY_FILE_S = 0.05       # one bundle file


class FakeOps:
    """Files per node + a record store. Copies take real time; a copy reading
    from the source succeeds in the fake: the logic must decide that a crash
    during it is a failure."""

    def __init__(self, ev, precopy=None, periodic=None, zombie=False):
        self.ev = ev
        self.files = {A: {f"{BUNDLE}/{f}" for f in FILES}}
        if precopy:
            self.files[B] = {f"{BUNDLE}.pre/{f}" for f in FILES}
        self.pre = precopy
        self.per = periodic           # {"ok", "round", "node", "replay_entries"}
        if periodic and periodic.get("ok"):
            self.files.setdefault(periodic["node"], set()).update(
                f"{PER_DIR}/{f}" for f in FILES)
        self.zombie = zombie
        self.store = {}
        self.kills = []
        self.launched = []
        self.lock = threading.Lock()

    now = staticmethod(time.perf_counter)

    def wait_saved(self):
        pass

    def stat_files(self, node, d):
        return {f: 100 for f in FILES}

    def _has(self, node, path):
        with self.lock:
            return path in self.files.get(node, set())

    def _add(self, node, path):
        with self.lock:
            self.files.setdefault(node, set()).add(path)

    def copy_dir(self, src, src_dir, node, dst_dir):
        snap = [p for p in self.files.get(src, set()) if p.startswith(src_dir + "/")]
        time.sleep(COPY_DIR_S)
        for p in snap:
            self._add(node, dst_dir + p[len(src_dir):])
        return bool(snap)

    def copy_file(self, src, src_path, dst, dst_path, expect, transport):
        if not self._has(src, src_path):
            return False
        time.sleep(COPY_FILE_S)
        self._add(dst, dst_path)
        return True

    def rv_put(self, key, value, via):
        self.store[key] = value
        return {"ok": 1, "ms": 2.0}

    def rv_get(self, key, via):
        return {"ok": 1, "ms": 1.5, "value": self.store[key]} if key in self.store else {"ok": 0}

    def precopy_status(self):
        return self.pre

    def periodic_fetch(self):
        if not self.per or not self.per.get("ok"):
            return {"ok": False}
        node = self.per["node"]
        if not all(self._has(node, f"{PER_DIR}/{f}") for f in FILES):
            return {"ok": False}
        time.sleep(COPY_FILE_S)
        for f in FILES:
            self._add(self.ev.dst, f"{BUNDLE}/{f}")
        return dict(self.per)

    early = None

    def set_early(self, nodes):          # early copies placed and their record published
        self.early = {"nodes": list(nodes), "dir": EARLY_DIR, "round": 29,
                      "replay_entries": 29000}
        for n in nodes:
            self.files.setdefault(n, set()).update(f"{EARLY_DIR}/{f}" for f in FILES)
        self.store[record_key("robot_001", 0, "t4_t") + ":early"] = "early"

    def early_status(self):
        return self.early

    def sync_replica(self, src, src_dir, node, early_dir, dst_dir):
        assert dst_dir != early_dir
        time.sleep(COPY_DIR_S / 2)
        for f in FILES:
            self._add(node, f"{dst_dir}/{f}")
        return True, 1000

    def early_fetch(self, key):
        if not self.rv_get(key, self.ev.dst).get("ok"):
            return {"ok": False, "found": False}
        for f in FILES:
            self._add(self.ev.dst, f"{BUNDLE}/{f}")
        return {"ok": True, "found": True, "node": self.early["nodes"][0], "round": 29,
                "replay_entries": 29000}

    def seed_dir(self, node, from_dir, to_dir):
        for p in [p for p in self.files.get(node, set()) if p.startswith(from_dir + "/")]:
            self._add(node, to_dir + p[len(from_dir):])
        return True

    def promote_dir(self, node, from_dir, to_dir):
        moved = [p for p in self.files.get(node, set()) if p.startswith(from_dir + "/")]
        if len(moved) < len(FILES):
            return False
        self.clear_dir(node, to_dir)
        for p in moved:
            self._add(node, to_dir + p[len(from_dir):])
        return True

    def clear_dir(self, node, d):
        with self.lock:
            self.files[node] = {p for p in self.files.get(node, set())
                                if not p.startswith(d + "/")}

    def kill_source(self):
        self.kills.append(time.perf_counter())
        if not self.zombie:
            self.clear_dir(self.ev.src, self.ev.src_bundle)
        time.sleep(0.02)
        return True

    def kill_dst(self):
        pass

    def launch(self, restore):
        assert len(self.kills) == 1, "the source must be stopped before the relaunch"
        if restore:
            assert all(self._has(B, f"{BUNDLE}/{f}") for f in FILES)
        self.launched.append(restore)

    def wait_probe(self):
        ok = self.launched[-1]
        return {"restored": int(ok), "replay_entries_post": 29000 if ok else 0,
                "train_step_post": 5000 if ok else 0}


def event():
    return Event(robot_id="robot_001", cid=1, migration_index=0, src=A, dst=B,
                 nodes=[C, D], kill_point="random", src_bundle=BUNDLE,
                 dst_bundle=BUNDLE, replica_dir=lambda n: REPLICA, n_replicas=2,
                 exclude_dst=True, ns="t4_t", fl_round=30, replay_entries_pre=29000)


PRE_STATE = {"train_step": 5000, "replay_entries": 29000}
PER_OK = {"ok": True, "round": 29, "node": C, "replay_entries": 29000}
PRE = {"ok": True, "dir": BUNDLE + ".pre", "round": 29, "replay_entries": 28000,
       "ms": 900.0, "bytes": 1000}


def run(cond, delay=None, kill_point=None, precopy=None, periodic=None, early=None):
    ev = event()
    ops = FakeOps(ev, precopy, periodic, zombie=CONDITIONS[cond].zombie)
    if early:
        ops.set_early(early)
    crash = Crash(ops, delay)
    m = run_migration(ev, CONDITIONS[cond], ops, crash, kill_point, PRE_STATE)
    return m, ops


class TestDraws(unittest.TestCase):
    def test_seed0_matches_task3(self):
        s = seeds_for(0)
        self.assertEqual((s["crash_seed"], s["path_seed"]), (5, 6))

    def test_replicas_never_src_dst_and_stable(self):
        for cid in range(20):
            for k in range(5):
                rs = replica_set(7, cid, k, A, B, WORKERS, 2)
                self.assertEqual(sorted(rs), [C, D])
                self.assertEqual(rs, replica_set(7, cid, k, A, B, WORKERS, 2))
        many = [f"w{i}" for i in range(1, 9)]
        picks = {tuple(replica_set(7, c, 0, "w1", "w2", many, 2)) for c in range(20)}
        self.assertGreater(len(picks), 3)           # load spreads over workers

    def test_periodic_set_excludes_current_node(self):
        for cid in range(20):
            ps = periodic_set(7, cid, 10, A, WORKERS, 2)
            self.assertNotIn(A, ps)
            self.assertEqual(len(ps), 2)
            self.assertEqual(ps, periodic_set(7, cid, 11, A, WORKERS, 2))

    def test_plan_moves_between_workers(self):
        p = plan(6, 3, 5, A, WORKERS)
        for m in p:
            self.assertNotEqual(m["src"], m["dst"])
            self.assertIn(m["dst"], WORKERS)
        for a, b in zip(p, p[1:]):
            self.assertEqual(a["dst"], b["src"])

    def test_kill_points_rotate(self):
        pts = {kill_point_for(c, 0) for c in range(3)}
        self.assertEqual(len(pts), 3)


class TestRandomCrash(unittest.TestCase):
    def test_dht_crash_before_publish_loses_the_state(self):
        m, ops = run("dht_frl", 0.03)
        self.assertEqual((m["crash_phase"], m["published"], m["restored"]),
                         ("replicate", 0, 0))
        self.assertEqual(ops.files.get(C, set()), set())   # partial replica removed

    def test_dht_two_replicas_then_crash_restores_exact(self):
        m, _ = run("dht_frl", 2 * COPY_DIR_S + 0.03)     # after publish, during pull
        self.assertEqual((m["replicas_placed"], m["published"]), (2, 1))
        self.assertEqual((m["restored"], m["state_exact"], m["restored_stale"]), (1, 1, 0))
        self.assertGreaterEqual(m["files_from_replica"], 1)
        self.assertEqual(m["replica_nodes"], "w3+w4")

    def test_replicas_are_placed_in_parallel(self):
        # both copies done within ~one copy time: a crash after 1.5 copies is
        # already past Publish
        m, _ = run("dht_frl", COPY_DIR_S * 1.5)
        self.assertEqual((m["replicas_placed"], m["published"], m["restored"]), (2, 1, 1))
        self.assertLess(m["replicate_ms"], COPY_DIR_S * 1000 * 1.5)

    def test_store_rv_behaves_like_dht(self):
        m, _ = run("store_rv", 2 * COPY_DIR_S + 0.03)
        self.assertEqual((m["published"], m["restored"], m["state_exact"]), (1, 1, 1))

    def test_periodic_falls_back_to_periodic_copy(self):
        m, _ = run("periodic", COPY_FILE_S * 1.5, periodic=dict(PER_OK))
        self.assertEqual((m["crash_in_flight"], m["restored"], m["restored_stale"]), (1, 1, 1))
        self.assertEqual((m["served_by"], m["stale_rounds"], m["periodic_node"]),
                         ("periodic", 1, "w3"))
        self.assertEqual(m["state_exact"], 1)            # same learner state

    def test_periodic_without_copy_loses_state(self):
        m, _ = run("periodic", COPY_FILE_S * 0.5, periodic={"ok": False})
        self.assertEqual((m["restored"], m["restored_stale"]), (0, 0))

    def test_periodic_source_alive_uses_fresh_copy(self):
        m, _ = run("periodic", 2.0, periodic=dict(PER_OK))
        self.assertEqual((m["restored"], m["restored_stale"], m["served_by"]), (1, 0, "src"))
        self.assertEqual(m["periodic_fetch_ms"], "")

    def test_dht_periodic_covers_the_prepublish_window(self):
        m, _ = run("dht_periodic", 0.03, periodic=dict(PER_OK))
        self.assertEqual((m["published"], m["restored"], m["served_by"]), (0, 1, "periodic"))

    def test_point_to_point_crash_mid_transfer_loses_state(self):
        m, ops = run("tcp_scp", COPY_FILE_S * 1.5)
        self.assertEqual((m["crash_in_flight"], m["restored"]), (1, 0))
        self.assertEqual(ops.files.get(B, set()), set())

    def test_app_warm_falls_back_to_precopy(self):
        m, _ = run("app_warm", COPY_FILE_S * 1.5, precopy=dict(PRE))
        self.assertEqual((m["restored"], m["restored_stale"], m["served_by"]),
                         (1, 1, "precopy"))
        self.assertEqual(m["stale_rounds"], 1)

    def test_cold_restart_never_restores(self):
        m, ops = run("cold_restart", 0.0)
        self.assertEqual((m["restored"], m["fetch_attempts"], len(ops.kills)), (0, 0, 1))


class TestFailPointsAndAlive(unittest.TestCase):
    def test_dht_after_save_is_after_publish(self):
        m, _ = run("dht_frl", None, "after_save")
        self.assertEqual((m["published"], m["restored"], m["files_from_src"]), (1, 1, 0))
        self.assertEqual(m["crash_phase"], "publish")

    def test_direct_after_save_loses_state(self):
        m, _ = run("tcp_scp", None, "after_save")
        self.assertEqual(m["restored"], 0)

    def test_direct_mid_transfer_loses_state(self):
        m, _ = run("tcp_scp", None, "mid_transfer")
        self.assertEqual((m["restored"], m["files_from_src"]), (0, 1))

    def test_after_transfer_restores(self):
        for cond in ("tcp_scp", "dht_frl", "store_rv"):
            m, _ = run(cond, None, "after_transfer")
            self.assertEqual((m["restored"], m["state_exact"]), (1, 1), cond)

    def test_alive_no_crash(self):
        for cond in ("dht_frl", "store_rv", "tcp_scp", "periodic"):
            m, ops = run(cond, None, None, periodic=dict(PER_OK))
            self.assertEqual((m["crash_in_flight"], m["fault_injected"], m["restored"]),
                             (0, 0, 1), cond)
            self.assertEqual(m["kill_point"], "none")
            self.assertEqual(len(ops.kills), 1)          # normal stop of the source

    def test_zombie_source_keeps_its_files(self):
        m, ops = run("p1_gate_off", None, None)
        self.assertEqual(m["restored"], 1)
        self.assertTrue(all(f"{BUNDLE}/{f}" in ops.files[A] for f in FILES))


class TestDhtWarm(unittest.TestCase):
    def test_early_set_ignores_only_the_current_node(self):
        sets = [early_set(7, c, 0, A, WORKERS, 2) for c in range(20)]
        self.assertTrue(all(A not in s and len(s) == 2 for s in sets))
        self.assertTrue(any(B in s for s in sets))      # B is the real destination

    def test_crash_at_once_restores_the_early_copy(self):
        m, ops = run("dht_warm", 0.0, early=[C, D])
        self.assertEqual((m["published"], m["served_by"], m["early_found"]), (0, "early", 1))
        self.assertEqual((m["restored"], m["restored_stale"], m["state_exact"],
                          m["stale_rounds"]), (1, 1, 1, 1))
        self.assertEqual({p for p in ops.files[C]}, {f"{EARLY_DIR}/{f}" for f in FILES})

    def test_no_crash_sends_only_the_delta_and_restores_fresh(self):
        m, _ = run("dht_warm", None, early=[C, D])
        self.assertEqual((m["replicas_placed"], m["published"], m["restored"],
                          m["restored_stale"], m["state_exact"]), (2, 1, 1, 0, 1))
        self.assertEqual(m["early_ok"], 2)

    def test_replica_on_the_destination_is_used_first(self):
        m, _ = run("dht_warm", COPY_DIR_S, early=[B, C])
        self.assertEqual((m["restored"], m["restored_stale"], m["files_from_src"]), (1, 0, 0))

    def test_without_early_copy_it_behaves_like_dht_frl(self):
        m, _ = run("dht_warm", 0.03)
        self.assertEqual((m["early_ok"], m["early_found"], m["restored"]), (0, 0, 0))
        m, _ = run("dht_warm", None)
        self.assertEqual((m["replicas_placed"], m["restored"]), (2, 1))


if __name__ == "__main__":
    unittest.main(verbosity=2)
