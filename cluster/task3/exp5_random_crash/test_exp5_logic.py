"""Unit tests for exp5_logic with fake cluster operations that take real (short)
time, so a random crash can land in the middle of a step.

    python3 cluster/task3/exp5_random_crash/test_exp5_logic.py
"""
import os
import sys
import threading
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "exp1_source_failure"))
sys.path.insert(0, HERE)

from exp1_logic import FILES, Event                    # noqa: E402
from exp5_logic import (EXP5_CONDITIONS, RELAY_CONDITIONS,  # noqa: E402
                        crash_delay, run_migration)

A, B, C = "nodeA", "nodeB", "nodeC"          # src, dst, third node (replica)
BUNDLE = "/tmp/swiftbot_exp5_x/inst/robot_001"
REPLICA = "/tmp/swiftbot_exp5_x/replicas/robot_001"
COPY_DIR_S = 0.10        # replica placement
COPY_FILE_S = 0.05       # one bundle file


class FakeOps:
    """Files per node + a DHT dict. Copies take real time; a copy reading from
    the source succeeds in the fake (as an open file may on a real node): the
    logic, not the fake, must decide that a crash during it is a failure."""

    def __init__(self, ev, precopy=None):
        self.ev = ev
        self.files = {A: {f"{BUNDLE}/{f}" for f in FILES}}
        if precopy:
            self.files[B] = {f"{BUNDLE}.pre/{f}" for f in FILES}
        self.pre = precopy
        self.dht = {}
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

    def dht_put(self, key, value, via):
        self.dht[key] = value
        return {"ok": 1, "ms": 2.0}

    def dht_get(self, key, via):
        return {"ok": 1, "ms": 1.5, "value": self.dht[key]} if key in self.dht else {"ok": 0}

    def precopy_status(self):
        return self.pre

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
        self.clear_dir(self.ev.src, self.ev.src_bundle)
        self.clear_dir(self.ev.src, self.ev.src_bundle + ".pre")
        time.sleep(0.02)
        return True

    def kill_dst(self):
        pass

    def launch(self, restore):
        assert len(self.kills) == 1, "the source must be gone before the relaunch"
        if restore:
            assert all(self._has(B, f"{BUNDLE}/{f}") for f in FILES)
        self.launched.append(restore)

    def wait_probe(self):
        return {"restored": int(self.launched[-1]), "replay_entries_post": 1000}


def event():
    return Event(robot_id="robot_001", cid=1, migration_index=0, src=A, dst=B,
                 nodes=[C, A, B], kill_point="random", src_bundle=BUNDLE,
                 dst_bundle=BUNDLE, replica_dir=lambda n: REPLICA, n_replicas=1,
                 exclude_dst=True, ns="exp5_t", fl_round=30, replay_entries_pre=29000)


def run(cond, delay, precopy=None):
    ev = event()
    ops = FakeOps(ev, precopy)
    m = run_migration(ev, EXP5_CONDITIONS[cond], ops, delay,
                      relay=cond in RELAY_CONDITIONS)
    return m, ops


PRE = {"ok": True, "dir": BUNDLE + ".pre", "round": 29, "replay_entries": 28000,
       "ms": 900.0, "bytes": 1000}


class TestDelays(unittest.TestCase):
    def test_same_delay_in_every_condition_and_in_window(self):
        d = [crash_delay(5, c, k, 5.0) for c in range(20) for k in range(5)]
        self.assertEqual(d, [crash_delay(5, c, k, 5.0) for c in range(20) for k in range(5)])
        self.assertTrue(all(0 <= x <= 5.0 for x in d))
        self.assertGreater(len(set(d)), 90)


class TestRandomCrash(unittest.TestCase):
    def test_dht_crash_before_publish_loses_the_state(self):
        m, ops = run("dht_frl", 0.03)                # during replica placement
        self.assertEqual((m["crash_in_flight"], m["crash_phase"]), (1, "replicate"))
        self.assertEqual((m["replicas_placed"], m["published"]), (0, 0))
        self.assertEqual((m["restored"], m["dht_found"]), (0, 0))
        self.assertEqual(ops.files.get(C, set()), set())     # partial replica removed

    def test_dht_crash_after_publish_restores_from_replica(self):
        m, _ = run("dht_frl", COPY_DIR_S + 0.02)     # during the transfer
        self.assertEqual((m["crash_in_flight"], m["published"]), (1, 1))
        self.assertTrue(m["crash_phase"].startswith("transfer:"))
        self.assertEqual(m["restored"], 1)
        self.assertGreaterEqual(m["files_from_replica"], 1)

    def test_crash_after_the_migration_is_a_normal_stop(self):
        for cond in ("dht_frl", "app_cold", "tcp_scp"):
            m, ops = run(cond, 2.0)
            self.assertEqual((m["crash_in_flight"], m["restored"]), (0, 1), cond)
            self.assertEqual(m["crash_phase"], "after_migration")
            self.assertEqual(len(ops.kills), 1)

    def test_point_to_point_crash_mid_transfer_loses_the_state(self):
        for cond in ("app_cold", "tcp_scp"):
            m, ops = run(cond, COPY_FILE_S * 1.5)    # during the 2nd file
            self.assertEqual((m["crash_in_flight"], m["restored"]), (1, 0), cond)
            self.assertEqual(m["crash_phase"], "transfer:replay_buffer.pkl")
            self.assertEqual(ops.files.get(B, set()), set())  # nothing half-restored

    def test_copy_running_when_the_source_dies_counts_as_failed(self):
        # the fake copy would succeed; the crash during it must still fail it
        m, _ = run("app_cold", COPY_FILE_S * 0.5)
        self.assertEqual((m["files_from_src"], m["restored"]), (0, 0))

    def test_app_warm_falls_back_to_the_precopy(self):
        m, _ = run("app_warm", COPY_FILE_S * 1.5, precopy=dict(PRE))
        self.assertEqual((m["crash_in_flight"], m["restored"], m["restored_stale"]),
                         (1, 1, 1))
        self.assertEqual((m["served_by"], m["stale_rounds"]), ("precopy", 1))

    def test_app_warm_without_precopy_loses_the_state(self):
        m, _ = run("app_warm", COPY_FILE_S * 1.5, precopy={"ok": False})
        self.assertEqual((m["restored"], m["restored_stale"]), (0, 0))

    def test_relay_crash_before_the_relay_copy_loses_the_state(self):
        m, ops = run("relay", 0.03)                  # during the copy to the relay
        self.assertEqual((m["crash_phase"], m["replicas_placed"], m["published"]),
                         ("replicate", 0, 0))
        self.assertEqual(m["restored"], 0)
        self.assertEqual(ops.files.get(C, set()), set())

    def test_relay_destination_fetches_only_from_the_relay(self):
        m, ops = run("relay", 2.0)                   # crash after the migration
        self.assertEqual((m["crash_in_flight"], m["published"], m["restored"]), (0, 1, 1))
        self.assertEqual((m["files_from_src"], m["files_from_replica"]), (0, len(FILES)))
        self.assertEqual(m["replicas_placed"], 1)
        self.assertTrue(all(f"{REPLICA}/{f}" in ops.files[C] for f in FILES))

    def test_relay_crash_after_publish_restores_from_the_relay(self):
        m, _ = run("relay", COPY_DIR_S + 0.02)       # during the fetch from the relay
        self.assertEqual((m["crash_in_flight"], m["published"], m["restored"]), (1, 1, 1))
        self.assertTrue(m["crash_phase"].startswith("transfer:"))

    def test_cold_restart_never_restores(self):
        m, ops = run("cold_restart", 0.0)
        self.assertEqual((m["restored"], m["fetch_attempts"]), (0, 0))
        self.assertEqual(len(ops.kills), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
