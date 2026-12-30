"""Task4 summary: one row per run, then mean ± 95% CI across seeds per
(study, condition). Reads results/<study>/<cond>/seed<s>/<stamp>/ (the newest
stamp per seed is used unless --all-stamps).

    python3 cluster/task4/evaluation/summarize.py --results cluster/task4/results

Writes <results>/summary_runs.csv and <results>/summary_ci.csv and prints a
markdown table. Metrics per run:
  events, kill_ok           migrations recorded / source kills confirmed
  exact_pct                 restored learner == pre-migration learner state
  stale_pct                 restored an older copy (warm pre-copy, periodic copy)
  lost_pct                  started cold (state lost)
  downtime_med_s / _p95_s   freeze -> state loaded on the destination
  mtt_med_s                 trigger -> done
  final_return              fleet mean eval return over the last LAST_K rounds
  final_train_steps         fleet mean SAC train_step at the last round
  periodic_mb_per_round     periodic copies: MB received per round, whole fleet
  periodic_save_ms          periodic copies: mean bundle save time on the robot
  p1_dup_rounds, p1_dup_l2, p1_dropped   P1 study (duplicate updates)
"""
from __future__ import annotations

import argparse
import csv
import glob
import math
import os
import statistics as st

LAST_K = 5
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}
METRICS = ["events", "kill_ok", "exact_pct", "stale_pct", "lost_pct", "downtime_med_s",
           "downtime_p95_s", "mtt_med_s", "final_return", "final_train_steps",
           "periodic_mb_per_round", "periodic_save_ms", "p1_dup_rounds", "p1_dup_l2",
           "p1_dropped"]


def rows(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def num(x, default=None):
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def pct(xs):
    return round(100.0 * sum(xs) / len(xs), 2) if xs else ""


def quantile(xs, q):
    if not xs:
        return ""
    xs = sorted(xs)
    i = min(len(xs) - 1, max(0, int(math.ceil(q * len(xs))) - 1))
    return xs[i]


def one_run(d: str) -> dict:
    ev = rows(os.path.join(d, "migration_events.csv"))
    tl = rows(os.path.join(d, "task_logs.csv")) or rows(os.path.join(d, "task_logs.partial.csv"))
    out: dict = {"events": len(ev)}
    if ev:
        out["kill_ok"] = sum(num(r.get("kill_ok"), 0) == 1 for r in ev)
        restored = [num(r.get("restored"), 0) == 1 for r in ev]
        out["exact_pct"] = pct([num(r.get("state_exact"), 0) == 1 for r in ev])
        out["stale_pct"] = pct([num(r.get("restored_stale"), 0) == 1 for r in ev])
        out["lost_pct"] = pct([not x for x in restored])
        dt = [num(r.get("downtime_ms")) / 1000 for r in ev if num(r.get("downtime_ms")) is not None]
        mtt = [num(r.get("total_MTT_ms")) / 1000 for r in ev if num(r.get("total_MTT_ms")) is not None]
        out["downtime_med_s"] = round(st.median(dt), 3) if dt else ""
        out["downtime_p95_s"] = round(quantile(dt, 0.95), 3) if dt else ""
        out["mtt_med_s"] = round(st.median(mtt), 3) if mtt else ""
    if tl:
        by_round: dict = {}
        for r in tl:
            rd = num(r.get("fl_round"))
            if rd is None:
                continue
            by_round.setdefault(int(rd), []).append(r)
        last = sorted(by_round)[-LAST_K:]

        def fleet_mean(rd):
            # A P1 zombie source pushes a second row for its robot in a round:
            # average per robot first so no robot counts twice.
            per: dict = {}
            for r in by_round[rd]:
                per.setdefault(r.get("robot_id"), []).append(num(r.get("eval_return"), 0.0))
            return st.mean(st.mean(v) for v in per.values())
        rets = [fleet_mean(rd) for rd in last]
        out["final_return"] = round(st.mean(rets), 2) if rets else ""
        steps: dict = {}
        for r in by_round[sorted(by_round)[-1]]:
            steps[r.get("robot_id")] = num(r.get("training_step"), 0.0)
        out["final_train_steps"] = round(st.mean(steps.values()), 0) if steps else ""
    per = [r for r in rows(os.path.join(d, "periodic_copies.csv"))
           if num(r.get("skipped_busy"), 0) == 0]
    if per:
        rounds = {r["round"] for r in per}
        out["periodic_mb_per_round"] = round(
            sum(num(r.get("bytes_received"), 0) for r in per) / 2**20 / max(1, len(rounds)), 3)
        sv = [num(r.get("save_ms")) for r in per if num(r.get("save_ms")) is not None]
        out["periodic_save_ms"] = round(st.mean(sv), 1) if sv else ""
    p1 = [r for r in rows(os.path.join(d, "p1_rounds.csv")) if r.get("phase") == "fit"]
    if p1:
        out["p1_dup_rounds"] = sum(num(r.get("dup_robots"), 0) > 0 for r in p1)
        l2 = [num(r.get("dup_l2_mean")) for r in p1 if num(r.get("dup_l2_mean")) is not None]
        out["p1_dup_l2"] = round(st.mean(l2), 5) if l2 else ""
        out["p1_dropped"] = sum(num(r.get("dropped"), 0) for r in p1)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default=os.path.join(os.path.dirname(__file__), "..", "results"))
    p.add_argument("--all-stamps", action="store_true")
    a = p.parse_args()
    runs = []
    for seed_dir in sorted(glob.glob(os.path.join(a.results, "*", "*", "seed*"))):
        stamps = sorted(d for d in glob.glob(os.path.join(seed_dir, "*")) if os.path.isdir(d))
        for d in (stamps if a.all_stamps else stamps[-1:]):
            study = os.path.basename(os.path.dirname(os.path.dirname(seed_dir)))
            cond = os.path.basename(os.path.dirname(seed_dir))
            runs.append({"study": study, "condition": cond,
                         "seed": os.path.basename(seed_dir)[4:],
                         "stamp": os.path.basename(d), **one_run(d)})
    if not runs:
        print(f"no runs under {a.results}")
        return
    keys = ["study", "condition", "seed", "stamp"] + METRICS
    with open(os.path.join(a.results, "summary_runs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(runs)
    groups: dict = {}
    for r in runs:
        groups.setdefault((r["study"], r["condition"]), []).append(r)
    ci_rows = []
    for (study, cond), rs in sorted(groups.items()):
        row = {"study": study, "condition": cond, "n_seeds": len(rs)}
        for m in METRICS:
            xs = [num(r.get(m)) for r in rs if num(r.get(m)) is not None]
            if not xs:
                continue
            mean = st.mean(xs)
            half = T95.get(len(xs) - 1, 1.96) * st.stdev(xs) / math.sqrt(len(xs)) if len(xs) > 1 else 0.0
            row[m] = round(mean, 3)
            row[m + "_ci95"] = round(half, 3)
        ci_rows.append(row)
    ci_keys = ["study", "condition", "n_seeds"] + [k for m in METRICS for k in (m, m + "_ci95")]
    with open(os.path.join(a.results, "summary_ci.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=ci_keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(ci_rows)
    show = ["exact_pct", "stale_pct", "lost_pct", "downtime_med_s", "final_return",
            "final_train_steps", "periodic_mb_per_round"]
    print("| study | condition | seeds | " + " | ".join(show) + " |")
    print("|" + "---|" * (3 + len(show)))
    for r in ci_rows:
        cells = [f"{r[m]} ± {r[m + '_ci95']}" if m in r else "" for m in show]
        print(f"| {r['study']} | {r['condition']} | {r['n_seeds']} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
