"""precrash study: the source dies before its planned migration starts.
Run: python test_precrash.py"""
import json
import os
import sys
import threading
import time
import types
import unittest

sys.modules.setdefault("redis", types.ModuleType("redis"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import task4_logic as L  # noqa: E402
import task4_runner as R  # noqa: E402
from test_task4_logic import A, B, BUNDLE, C, D, FILES, FakeOps, event  # noqa: E402

RID = "robot_001"
KEY = lambda j, x="": L.record_key(RID, j, "t4_t") + x      # noqa: E731


class Ops(FakeOps):
    """The robot had finished `step` steps; every copy carries its own step."""

    def __init__(self, ev, step=28000, rd=28, pre=None, per=None, recs=None):
        super().__init__(ev)
        self.at = {"train_step": step, "replay_entries": step, "round": rd}
        self.pre_c, self.per_c, self.recs, self.asked = pre, per, recs or {}, []
        self.got = None

    def progress(self):
        assert self.kills, "read after the kill: nothing can change any more"
        return self.at

    def _put(self, step):
        for f in FILES:
            self._add(B, f"{BUNDLE}/{f}")
        self.got = step

    def precopy_at_crash(self):
        assert not self.kills, "judged at the crash, not after it"
        return self.pre_c

    def promote_dir(self, node, a, b):
        self._put(self.pre_c["step"])
        return True

    def periodic_fetch(self):
        if self.per_c is None:
            return {"ok": False}
        self._put(self.per_c)
        return {"ok": True, "round": self.per_c // 1000, "node": C}

    def recorded_fetch(self, keys):
        self.asked = [k for k, _ in keys]
        for k, what in keys:
            if k in self.recs:
                self._put(self.recs[k])
                return {"ok": True, "found": True, "what": what, "node": C}
        return {"ok": False, "found": False}

    def wait_probe(self):
        s = self.got if self.launched[-1] else 0
        return {"restored": int(self.launched[-1]), "replay_entries_post": s, "train_step_post": s}


def crash(cond, k=1, **kw):
    ev = event()
    ev.migration_index = k
    ops = Ops(ev, **kw)
    return L.run_crash_before(ev, L.CONDITIONS[cond], ops), ops


def res(m):
    return m["served_by"], m["steps_lost"], m["state_exact"]


class CrashBefore(unittest.TestCase):
    def test_methods_without_an_earlier_copy_start_cold(self):
        for c in ("tcp_scp", "app_cold", "cold_restart", "store_rv", "dht_warm", "app_warm"):
            m, ops = crash(c)
            self.assertEqual((res(m), ops.launched), (("none", 28000, 0), [False]), c)

    def test_every_relocating_method_uses_a_recorded_older_copy(self):
        for c in ("store_rv", "store_warm", "dht_warm", "dht_warm2"):
            m, _ = crash(c, recs={KEY(0): 5000})
            self.assertEqual(res(m), ("older", 23000, 0), c)
            self.assertEqual(m["restored_stale"], 1)

    def test_own_early_copy_comes_first_and_is_exact(self):
        m, ops = crash("dht_warm", step=29000, rd=29, recs={KEY(1, ":early"): 29000, KEY(0): 5000})
        self.assertEqual(res(m), ("early", 0, 1))
        self.assertEqual(m["crash_phase"], "before:trained")
        self.assertEqual(ops.asked, [KEY(1, ":early"), KEY(0), KEY(0, ":early")])

    def test_second_copy_covers_the_last_round(self):
        # during the last fit: the copy of the round before is still exact
        self.assertEqual(res(crash("dht_warm2", recs={KEY(1, ":early"): 28000})[0]), ("early", 0, 1))
        # last fit done, its copy not: one round lost
        self.assertEqual(res(crash("dht_warm2", step=29000, rd=29,
                                   recs={KEY(1, ":early"): 28000})[0]), ("early", 1000, 0))

    def test_store_rv_never_looks_for_early_copies(self):
        _, ops = crash("store_rv", k=2)
        self.assertEqual(ops.asked, [KEY(1), KEY(0)])

    def test_periodic_and_warm(self):
        self.assertEqual(res(crash("periodic", per=28000)[0]), ("periodic", 0, 1))
        self.assertEqual(res(crash("dht_periodic", per=27000, recs={KEY(0): 5000})[0]),
                         ("periodic", 1000, 0))
        self.assertEqual(res(crash("app_warm", pre={"dir": "x", "step": 28000, "round": 29})[0]),
                         ("precopy", 0, 1))

    def test_crash_after_the_start_also_falls_back(self):
        ev = event()
        ev.migration_index = 1
        for older, want in ((True, "older"), (False, "none")):
            ops = Ops(ev, recs={KEY(0): 5000})
            m = L.run_migration(ev, L.CONDITIONS["store_rv"], ops, L.Crash(ops, 0.0), None,
                                {"train_step": 29000, "replay_entries": 29000}, use_older=older)
            self.assertEqual(m["served_by"], want)

    def test_new_columns_are_written(self):
        m, _ = crash("store_rv")
        self.assertFalse(set(m) - set(L.EventWriter.FIELDNAMES) - {"early_ok"})


class Fetch(unittest.TestCase):
    """T4Ops.recorded_fetch: only live, published, non-source copies."""

    def ops(self, recs, dst=B, src=A):
        o = R.T4Ops.__new__(R.T4Ops)
        o.ev = types.SimpleNamespace(robot_id=RID, dst=dst, src=src, dst_bundle=BUNDLE)
        o.cid, self.used = 1, []
        o.rv_get = lambda key, via: ({"ok": 1, "value": json.dumps(recs[key])} if key in recs
                                     else {"ok": 0})
        R.run_copy = lambda node, cid, cmd, what, **k: (
            self.used.append(what), types.SimpleNamespace(returncode=0, stdout=""))[1]
        return o

    def test_skips_source_role_and_crashed_node(self):
        rec = {"locs": [{"node": D, "path": "/s", "role": "src"},
                        {"node": A, "path": "/r", "role": "replica"},
                        {"node": C, "path": "/r", "role": "replica"}]}
        g = self.ops({"k0": rec}).recorded_fetch([("k1:early", "early"), ("k0", "older")])
        self.assertEqual((g["ok"], g["node"], g["what"], len(self.used)), (True, C, "older", 1))
        rec["locs"] = rec["locs"][:2]
        g = self.ops({"k0": rec}).recorded_fetch([("k0", "older")])
        self.assertEqual((g["ok"], g["found"], self.used), (False, True, []))

    def test_warm_precopy_judged_at_the_crash(self):
        done = threading.Event()
        st = {"for_round": 30, "dst": B, "ok": True, "done": done, "dir": "d", "round": 29}
        o = self.ops({})
        o.ev.fl_round = 30
        o.precopy = types.SimpleNamespace(lock=threading.Lock(), state={RID: st})
        self.assertIsNone(o.precopy_at_crash())             # still running
        done.set()
        self.assertEqual(o.precopy_at_crash()["dir"], "d")
        st["dst"] = C                                        # wrong guess
        self.assertIsNone(o.precopy_at_crash())


class LateEarlyCopy(unittest.TestCase):
    def test_late_copy_never_replaces_the_previous_one(self):
        cmds = []

        def run_copy(node, cid, cmd, what, **k):
            time.sleep(0.15 if "rsync" in cmd else 0)
            cmds.append(what)
            return types.SimpleNamespace(returncode=0, stdout="")
        R.run_copy, R.current_node = run_copy, lambda rid: A
        cfg = types.SimpleNamespace(client_nodes=[A, B, C, D], checkpoint_base="/x")
        rec = {}
        store = types.SimpleNamespace(put=lambda k, v, via: rec.update({k: v}) or {"ok": 1})
        e = R.EarlyReplicas(cfg, 2, 7, store, "t4_t", lambda rid: 0)
        for rd, die in ((28, None), (29, 0.05)):             # dht_warm2: 2nd copy is late
            if die:
                threading.Timer(die, e.deaths.died, (RID, 0)).start()
            cmds.clear()
            e.start({"robot_id": RID, "round": rd, "for_round": 30, "epoch": 0})
            e.state[RID]["done"].wait(5)
            self.assertEqual(sum("swap" in c for c in cmds), 0 if die else 2)
        self.assertEqual(json.loads(rec[KEY(0, ":early")])["round"], 28)


if __name__ == "__main__":
    unittest.main()
