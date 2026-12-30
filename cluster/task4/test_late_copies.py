"""A background copy that completes after the source died must not count
(early copies of dht_warm, periodic copies). Run: python test_late_copies.py"""
import os
import sys
import tempfile
import threading
import time
import types
import unittest

sys.modules.setdefault("redis", types.ModuleType("redis"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import task4_runner as R  # noqa: E402

W = ["w1", "w2", "w3", "w4"]
CFG = types.SimpleNamespace(client_nodes=W, checkpoint_base="/x")
RID = "robot_001"


class Dht:
    def __init__(self):
        self.rec = {}

    def put(self, key, val, via):
        self.rec[key] = val
        return {"ok": 1}


class LateCopies(unittest.TestCase):
    def setUp(self):
        self.cmds, self.delay, self.slow = [], 0.15, {}

        def run_copy(node, cid, cmd, what, **k):
            if "rsync" in cmd:
                time.sleep(self.slow.get(node, self.delay))
            self.cmds.append((node, cmd))
            return types.SimpleNamespace(returncode=0, stdout="Total bytes received: 10\n7\n")
        R.run_copy, R.current_node = run_copy, lambda rid: "w1"

    def early(self, die_after=None, epoch=0, info_epoch=0):
        d = Dht()
        e = R.EarlyReplicas(CFG, 2, 7, d, "t", lambda rid: 0)
        if die_after is not None:
            threading.Timer(die_after, e.deaths.died, (RID, epoch)).start()
        e.start({"robot_id": RID, "round": 29, "for_round": 30, "epoch": info_epoch})
        e.state[RID]["done"].wait(5)
        return e, d

    def test_early_before_the_crash_counts(self):
        e, d = self.early(die_after=0.6)
        self.assertEqual((len(e.status(RID, 30)["nodes"]), len(d.rec)), (2, 1))

    def test_early_after_the_crash_is_no_copy(self):
        e, d = self.early(die_after=0.05)
        self.assertEqual((e.status(RID, 30), d.rec), (None, {}))

    def test_dead_source_publishes_nothing(self):       # one copy in time, one late
        t = R.L.early_set(7, 1, 0, "w1", W, 2)
        self.slow = {t[0]: 0.05, t[1]: 0.4}
        e, d = self.early(die_after=0.2)
        self.assertEqual((e.status(RID, 30), d.rec), (None, {}))

    def test_early_announced_by_a_dead_source(self):
        e, d = self.early(die_after=0.0)
        self.assertEqual((e.status(RID, 30), d.rec), (None, {}))

    def test_an_earlier_crash_does_not_matter(self):
        e, d = self.early(die_after=0.0, epoch=0, info_epoch=1)
        self.assertEqual(len(d.rec), 1)

    def periodic(self, p, rd, die_after=None):
        if die_after is not None:
            threading.Timer(die_after, p.deaths.died, (RID, 0)).start()
        p.start({"robot_id": RID, "round": rd, "epoch": 0})
        while RID in p.busy:
            time.sleep(0.01)

    def test_late_periodic_keeps_the_previous_copy(self):
        with tempfile.TemporaryDirectory() as out:
            p = R.PeriodicCopies(CFG, 2, 7, out)
            self.periodic(p, 28)
            self.assertEqual(p.latest(RID)["round"], 28)
            n = sum("mv " in c for _, c in self.cmds)
            self.periodic(p, 29, die_after=0.05)
            self.assertEqual(p.latest(RID)["round"], 28)
            self.assertEqual(sum("mv " in c for _, c in self.cmds), n)     # nothing swapped


if __name__ == "__main__":
    unittest.main()
