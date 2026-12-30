"""
Exp4 summary: runtime overhead of the overlay on a robot (the task2 SAC learner
and its DHT peer pinned to the same CPUs). Per condition (none = peer
suspended, idle, rate, max): training throughput, its change against `none`
paired by repeat (median and range over repeats), step-time p50/p99, the
peer's CPU use and the DHT load it served.
Prints the table and writes it to <figdir>/exp4_summary.csv.
Timeline mode (timeline.py): the robot's DHT peer over a normal run; prints its
CPU (all seconds, seconds with a robot migration, the rest), memory, traffic
and the DHT ops, and writes <figdir>/exp4tl_summary.csv. Fig. 6
(new_fig/fig6a,b.pdf) is drawn by make_ipdps_fig4.py with load_timeline().
Usage: python3 make_exp4_figures.py [--results DIR] [--timeline DIR] [--figdir DIR]
       Default: the newest job of each mode under task3/results/exp4_robot_overhead.
"""
import argparse
import csv
import glob
import json
import os
import statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_RES = os.path.join(HERE, "..", "results", "exp4_robot_overhead")
DEFAULT_FIG = os.path.join(HERE, "figures")
ORDER = ["none", "idle", "rate", "max"]


def newest_run(marker="exp4_windows.csv"):
    runs = sorted(glob.glob(os.path.join(DEFAULT_RES, "*", marker)),
                  key=os.path.getmtime)
    return os.path.dirname(runs[-1]) if runs else ""


def newest_timeline():
    return newest_run("exp4tl_samples.csv")


def read_csv(path, text=("condition",)):
    """Rows with every column but those in `text` as float ('' -> nan)."""
    if not os.path.exists(path):
        return []
    rows = list(csv.DictReader(open(path)))
    for r in rows:
        for k, v in r.items():
            if k not in text:
                r[k] = float(v) if v not in ("", None) else float("nan")
    return rows


def load(res_dir):
    rows = read_csv(os.path.join(res_dir, "exp4_windows.csv"))
    meta = [json.loads(line) for line in open(os.path.join(res_dir, "exp4_meta.jsonl"))]
    return rows, meta[-1] if meta else {}


def load_timeline(res_dir):
    """A timeline.py run: 1 s samples of the robot's peer (and learner), every
    DHT op (who = robot | ring), the training chunks, meta."""
    meta = [json.loads(line) for line in open(os.path.join(res_dir, "exp4tl_meta.jsonl"))]
    return {"meta": meta[-1] if meta else {},
            "samples": read_csv(os.path.join(res_dir, "exp4tl_samples.csv")),
            "events": read_csv(os.path.join(res_dir, "exp4tl_events.csv"),
                               text=("who", "op", "err")),
            "train": read_csv(os.path.join(res_dir, "exp4tl_train.csv"))}


def summarize_timeline(run):
    """One row: the peer's cost over the run, split into the samples that
    cover a robot migration (ending within 2 s after its put started) and
    the rest."""
    s, ev = run["samples"], run["events"]
    mig_t = [e["t_s"] for e in ev if e["who"] == "robot" and e["op"] == "put"]
    near = [any(0 <= r["t_s"] - t <= 2.0 for t in mig_t) for r in s]
    cpu = [r["peer_cpu_pct"] for r in s]
    mig_cpu = [c for c, n in zip(cpu, near) if n]
    rest_cpu = [c for c, n in zip(cpu, near) if not n]
    out = {"minutes": round(s[-1]["t_s"] / 60, 2), "samples": len(s),
           "peer_cpu_mean_pct": st.mean(cpu), "peer_cpu_max_pct": max(cpu),
           "peer_cpu_rest_mean_pct": st.mean(rest_cpu) if rest_cpu else float("nan"),
           "peer_cpu_mig_mean_pct": st.mean(mig_cpu) if mig_cpu else float("nan"),
           "peer_rss_start_mb": s[0]["peer_rss_mb"], "peer_rss_end_mb": s[-1]["peer_rss_mb"],
           "peer_rss_max_mb": max(r["peer_rss_mb"] for r in s),
           "peer_kb_per_s_mean": st.mean(r["peer_kb_per_s"] for r in s),
           "peer_msgs_per_s_mean": st.mean(r["peer_tx_msgs"] + r["peer_rx_msgs"] for r in s),
           "sac_cpu_med_pct": st.median(r["sac_cpu_pct"] for r in s),
           "sac_rss_end_mb": s[-1]["sac_rss_mb"]}
    for who in ("robot", "ring"):
        e = [x for x in ev if x["who"] == who]
        out[f"{who}_migrations"] = len({x["migration"] for x in e})
        out[f"{who}_ops_failed"] = sum(1 for x in e if not x["ok"])
        for op in ("put", "get"):
            ms = [x["ms"] for x in e if x["op"] == op]
            out[f"{who}_{op}_med_ms"] = st.median(ms) if ms else float("nan")
    if run["train"]:
        out["train_steps_per_s_med"] = st.median(t["steps_per_s"] for t in run["train"])
    return out


def write_rows(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v)
                        for k, v in r.items()})
    print("wrote", path)


def summarize(rows):
    base = {r["repeat"]: r["steps_per_s"] for r in rows if r["condition"] == "none"}
    conds = [c for c in ORDER if any(r["condition"] == c for r in rows)]
    conds += sorted({r["condition"] for r in rows} - set(conds))
    out = []
    for c in conds:
        ws = [r for r in rows if r["condition"] == c]
        rel = [100 * (r["steps_per_s"] / base[r["repeat"]] - 1)
               for r in ws if r["repeat"] in base]
        out.append({
            "condition": c, "windows": len(ws),
            "steps_per_s": st.median(r["steps_per_s"] for r in ws),
            "change_pct": st.median(rel) if rel else float("nan"),
            "change_min_pct": min(rel) if rel else float("nan"),
            "change_max_pct": max(rel) if rel else float("nan"),
            "step_p50_ms": st.median(r["p50_ms"] for r in ws),
            "step_p99_ms": st.median(r["p99_ms"] for r in ws),
            "peer_core_pct": st.median(100 * r["peer_cpu_s"] / r["wall_s"] for r in ws),
            "learner_cores": st.median(r["sac_cpu_s"] / r["wall_s"] for r in ws),
            "dht_ops_per_s": st.median(r["dht_ops_per_s"] for r in ws),
            "dht_failed": int(sum(r["dht_failed"] for r in ws)),
            "peer_kb_per_s": st.median((r["peer_tx_bytes"] + r["peer_rx_bytes"])
                                       / 1024 / r["wall_s"] for r in ws),
            "peer_rss_mb": st.median(r.get("peer_rss_mb", float("nan")) for r in ws),
            "sac_rss_mb": st.median(r.get("sac_rss_mb", float("nan")) for r in ws),
        })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="",
                    help="folder with exp4_windows.csv (default: newest job "
                         "under task3/results/exp4_robot_overhead)")
    ap.add_argument("--timeline", default="",
                    help="timeline.py job folder (default: the newest)")
    ap.add_argument("--figdir", default=DEFAULT_FIG)
    a = ap.parse_args()
    os.makedirs(a.figdir, exist_ok=True)
    res, tl = a.results or newest_run(), a.timeline or newest_timeline()
    if not res and not tl:
        raise SystemExit(f"no exp4 results under {DEFAULT_RES}")
    if res:
        bench(res, a.figdir)
    if tl:
        timeline(tl, a.figdir)


def timeline(res, figdir):
    run = load_timeline(res)
    t = summarize_timeline(run)
    m = run["meta"]
    print(f"\ntimeline: {res}\nring {m.get('ring_size', '?')} peers, "
          f"{t['minutes']:.1f} min, robot migrates every {m.get('migrate_every', '?')} s")
    print(f"robot peer CPU (% of a core): mean {t['peer_cpu_mean_pct']:.3f}, without a "
          f"migration {t['peer_cpu_rest_mean_pct']:.3f}, around a migration "
          f"{t['peer_cpu_mig_mean_pct']:.3f}, max {t['peer_cpu_max_pct']:.3f}")
    print(f"robot peer memory: {t['peer_rss_start_mb']:.1f} -> {t['peer_rss_end_mb']:.1f} MB "
          f"(max {t['peer_rss_max_mb']:.1f}); traffic {t['peer_kb_per_s_mean']:.2f} KB/s, "
          f"{t['peer_msgs_per_s_mean']:.1f} msgs/s")
    for who in ("robot", "ring"):
        print(f"{who}: {t[f'{who}_migrations']} migrations, {t[f'{who}_ops_failed']} ops "
              f"failed, median put {t[f'{who}_put_med_ms']:.1f} ms, get "
              f"{t[f'{who}_get_med_ms']:.1f} ms")
    print(f"learner: CPU {t['sac_cpu_med_pct']:.0f}% of a core, {t['sac_rss_end_mb']:.0f} MB, "
          f"{t.get('train_steps_per_s_med', float('nan')):.1f} steps/s")
    write_rows(os.path.join(figdir, "exp4tl_summary.csv"), [t])


def bench(res, figdir):
    rows, meta = load(res)
    summ = summarize(rows)
    print("results:", res)
    sac = meta.get("sac", {})
    print(f"robot: learner on CPUs {meta.get('sac_affinity', '?')} with "
          f"{sac.get('torch_threads', '?')} torch threads, peer on CPUs "
          f"{meta.get('peer_affinity', '?')}; {meta.get('cpu_model', '?')}; ring "
          f"{meta.get('ring_size', '?')} peers, k={meta.get('ksize', '?')}, "
          f"{meta.get('steps', '?')} steps per window, rate={meta.get('rate', '?')} ops/s")
    print(f"\n{'cond':5s} {'win':>3s} {'steps/s':>8s} {'change':>8s} {'(range)':>17s} "
          f"{'p50 ms':>7s} {'p99 ms':>7s} {'peer %core':>10s} {'DHT op/s':>9s} {'fail':>5s} "
          f"{'peer MB':>8s} {'SAC MB':>7s}")
    for s in summ:
        print(f"{s['condition']:5s} {s['windows']:3d} {s['steps_per_s']:8.1f} "
              f"{s['change_pct']:+7.2f}% ({s['change_min_pct']:+6.2f}..{s['change_max_pct']:+6.2f}%) "
              f"{s['step_p50_ms']:7.2f} {s['step_p99_ms']:7.2f} {s['peer_core_pct']:10.2f} "
              f"{s['dht_ops_per_s']:9.1f} {s['dht_failed']:5d} "
              f"{s['peer_rss_mb']:8.1f} {s['sac_rss_mb']:7.1f}")
    write_rows(os.path.join(figdir, "exp4_summary.csv"), summ)


if __name__ == "__main__":
    main()
