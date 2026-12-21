"""Unit tests for exp6_logic (and App-CR warm with its pre-copy on the wrong node).

    python3 cluster/task3/exp6_unknown_dst/test_exp6_logic.py
"""
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TASK3 = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(TASK3, "exp1_source_failure"))
sys.path.insert(0, os.path.join(TASK3, "exp5_random_crash"))
sys.path.insert(0, HERE)

from exp6_logic import Exp6EventWriter, draw_node, plan   # noqa: E402
from test_exp5_logic import COPY_FILE_S, run                # noqa: E402

NODES = ["n3", "n1", "n2"]


class TestPlan(unittest.TestCase):
    def plans(self, seed=6):
        return {cid: plan(seed, cid, 5, NODES[cid // 7], NODES) for cid in range(20)}

    def test_destination_and_guess_never_the_source(self):
        for p in self.plans().values():
            for m in p:
                self.assertNotEqual(m["dst"], m["src"])
                self.assertNotEqual(m["guess"], m["src"])
                self.assertIn(m["dst"], NODES)

    def test_the_robot_moves_where_the_draw_sent_it(self):
        for p in self.plans().values():
            for a, b in zip(p, p[1:]):
                self.assertEqual(b["src"], a["dst"])

    def test_same_plan_every_time(self):
        self.assertEqual(self.plans(), self.plans())

    def test_guess_is_right_about_half_the_time(self):
        right = [m["dst"] == m["guess"] for p in self.plans().values() for m in p]
        self.assertEqual(len(right), 100)
        self.assertTrue(35 <= sum(right) <= 65, sum(right))

    def test_draws_do_not_depend_on_node_order(self):
        a = draw_node("dst", 6, 3, 1, "n1", ["n1", "n2", "n3"])
        b = draw_node("dst", 6, 3, 1, "n1", ["n3", "n2", "n1"])
        self.assertEqual(a, b)

    def test_writer_has_the_new_columns(self):
        for c in ("dst_guess", "guess_right", "precopy_mb_sent", "crash_delay_s"):
            self.assertIn(c, Exp6EventWriter.FIELDNAMES)


class TestWarmWrongGuess(unittest.TestCase):
    def test_wrong_node_precopy_is_a_full_copy_with_no_fallback(self):
        # the runner reports no pre-copy for this destination (None)
        m, _ = run("app_warm", COPY_FILE_S * 1.5, precopy=None)
        self.assertEqual((m["crash_in_flight"], m["restored"], m["restored_stale"]),
                         (1, 0, 0))
        self.assertEqual(m["precopy_ok"], 0)

    def test_wrong_guess_and_no_crash_still_migrates(self):
        m, _ = run("app_warm", 2.0, precopy=None)
        self.assertEqual((m["restored"], m["served_by"]), (1, "src"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
