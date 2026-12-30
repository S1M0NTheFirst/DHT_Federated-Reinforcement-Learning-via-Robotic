"""
Exp3 ring build latency: how long a client's DHT peer takes to join the ring, vs
number of clients (25-800), drawn like fig5 (make_ipdps_fig4.py style).
bench.py does not record it (its ready_s starts after the peers joined), so it
comes from the ring host logs: each process logs "control port" when it starts
and "ready" once all its peers have joined (one after another, through the
bootstrap peer). Per process, (ready - control port) / peers joined = mean
join time per peer; median and IQR over all processes of the three rings.
The whole-ring span (first start -> last ready) is not used: it crosses node
clocks and is dominated by run.sh's staggered SSH launch (2-5 s at every size).
Whole ring: all processes join at once, so the ring is built when the slowest
process has all its peers joined: max over its processes of (ready - control
port), each on its own clock; median and min..max of the three rings. Against
it, N x the median join time per peer = the same ring built one client at a time.
Excluded: processes that started before the bootstrap process (node 0, process
0) was up; their first bootstrap found no peer, and _join's retry (1 s RPC
timeout + 1 s sleep) puts them at ~2 s. A launch race of the harness, counted
in the CSVs (race_excluded).
  build_latency.pdf/.png       : median join time per peer (IQR bars), one line per k
                                 (k=3 blue; k=8 black, dodged right so the bars stay apart)
  build_latency_total.pdf/.png : time to build the whole ring, measured (all clients at
                                 once) vs N x join time per peer (one at a time), log y
  figures/exp3_join.csv        : the join summary per k and ring size
  figures/exp3_build.csv       : the whole-ring summary per k and ring size
Usage: python3 make_build_latency_fig.py [--figdir DIR]
"""
import argparse
import csv
import glob
import json
import os
import re
import statistics as st
from collections import defaultdict
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np

import make_ipdps_fig4 as f4

HERE = os.path.dirname(os.path.abspath(__file__))
LOG_DIR = os.path.join(HERE, "..", "logs", "exp3_overlay_scale")
RES_DIR = os.path.join(HERE, "..", "results", "exp3_overlay_scale")
LOG_NAME = re.compile(r"ring_n(\d+)_t(\d+)_h(\d+)_p(\d+)\.log$")


def stamp(line):
    return datetime.strptime(line[:23], "%Y-%m-%d %H:%M:%S,%f").timestamp()


def job_ksize(job):
    meta = [json.loads(line) for line in open(os.path.join(RES_DIR, job, "exp3_meta.jsonl"))]
    return {(m["ring_size"], m["trial"]): m["ksize"] for m in meta}


RETRY_S = 1.0       # _join sleeps 1 s after a bootstrap that found no neighbours


def load_procs():
    """One record per ring process: k, clients, trial, node, start and ready (its
    own clock), peers joined, and race = it retried because it started before the
    bootstrap process was up."""
    procs = []
    for job_dir in sorted(glob.glob(os.path.join(LOG_DIR, "*"))):
        job = os.path.basename(job_dir)
        if not os.path.exists(os.path.join(RES_DIR, job, "exp3_meta.jsonl")):
            print("skip", job, "(no results: the job stopped before any ring)")
            continue
        ks = job_ksize(job)
        for path in glob.glob(os.path.join(job_dir, "ring_*.log")):
            m = LOG_NAME.search(path)
            if not m:
                continue
            n, trial, h, p = map(int, m.groups())
            start = ready = None
            for line in open(path, errors="replace"):
                if start is None and "control port" in line:
                    start = stamp(line)
                elif " ready: " in line:
                    ready = stamp(line)
                    local = int(re.search(r"ready: (\d+) nodes", line).group(1))
            if start is None or ready is None:
                continue
            procs.append({"job": job, "k": ks[(n, trial)], "clients": n, "trial": trial,
                          "node": h, "proc": p, "start": start, "ready": ready,
                          "joined": local - (1 if (h, p) == (0, 0) else 0)})  # peer 0 = bootstrap
    boot = {(r["job"], r["clients"], r["trial"]): r["ready"]
            for r in procs if (r["node"], r["proc"]) == (0, 0)}
    for r in procs:
        r["race"] = (r["ready"] - r["start"] >= RETRY_S
                     and r["start"] < boot[(r["job"], r["clients"], r["trial"])])
        if r["ready"] - r["start"] >= RETRY_S and not r["race"]:
            print("note: retried join not explained by the launch race:", r)
    return procs


def load(procs):
    """{(k, clients): [mean join ms per peer of one process, ...]}"""
    out = defaultdict(list)
    for r in procs:
        if r["joined"] > 0 and not r["race"]:
            out[(r["k"], r["clients"])].append(1000 * (r["ready"] - r["start"]) / r["joined"])
    return out


def summarize(data):
    rows = []
    for (k, n), v in sorted(data.items()):
        q25, med, q75 = (float(x) for x in np.percentile(v, [25, 50, 75]))
        rows.append({"k": k, "clients": n, "processes": len(v),
                     "join_p25_ms": round(q25, 3), "join_med_ms": round(med, 3),
                     "join_p75_ms": round(q75, 3), "join_mean_ms": round(st.mean(v), 3),
                     "join_max_ms": round(max(v), 3)})
    return rows


def summarize_build(procs, join_rows):
    """Whole ring per k and size: measured (slowest process, median and range of
    the rings) and N x the median join time per peer."""
    per_peer = {(r["k"], r["clients"]): r["join_med_ms"] for r in join_rows}
    rings, race = defaultdict(list), defaultdict(int)
    for r in procs:
        race[(r["k"], r["clients"])] += r["race"]
        if not r["race"]:
            rings[(r["k"], r["clients"], r["job"], r["trial"])].append(r["ready"] - r["start"])
    build = defaultdict(list)
    for (k, n, _job, _trial), d in rings.items():
        build[(k, n)].append(max(d))
    return [{"k": k, "clients": n, "rings": len(v), "race_excluded": race[(k, n)],
             "ring_med_s": round(st.median(v), 4), "ring_min_s": round(min(v), 4),
             "ring_max_s": round(max(v), 4),
             "one_at_a_time_s": round(n * per_peer[(k, n)] / 1000, 4)}
            for (k, n), v in sorted(build.items())]


def write_csv(rows, name):
    with open(os.path.join(HERE, "figures", name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


# Per k: color, line, marker, marker face, x dodge (in category units).
STYLE = {3: (f4.e2.DHT_BLUE, "-", "o", None, 0.0),
         8: ("black", "--", "^", "white", 0.12)}


def fig_build_latency(rows, figdir):
    sizes = sorted({r["clients"] for r in rows})
    fig, ax = plt.subplots(figsize=f4.FIGSIZE)
    for k in sorted({r["k"] for r in rows}):
        color, ls, marker, mfc, dx = STYLE.get(k, ("gray", ":", "s", "white", -0.12))
        rk = [r for r in rows if r["k"] == k]
        med = np.array([r["join_med_ms"] for r in rk])
        err = [med - [r["join_p25_ms"] for r in rk],
               np.array([r["join_p75_ms"] for r in rk]) - med]
        ax.errorbar([sizes.index(r["clients"]) + dx for r in rk], med, yerr=err,
                    color=color, ls=ls, marker=marker, ms=8 if mfc is None else 9,
                    mfc=mfc or color, mew=1.6, capsize=3,
                    lw=3.0 if mfc is None else 2.4, elinewidth=1.1,
                    label=f"Join time, $k={k}$")
    ax.set_xticks(range(len(sizes)))
    ax.set_xticklabels([str(n) for n in sizes])
    ax.set_xlabel("Number of clients")
    ax.set_ylabel("Join time per peer (ms)")
    top = max(r["join_p75_ms"] for r in rows) * 1.35
    ax.set_ylim(-0.03 * top, top)
    f4.frame(ax)
    ax.legend(loc="upper left", ncol=2, **f4.LEG)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(figdir, f"build_latency.{ext}"), bbox_inches="tight",
                    pad_inches=0.04, dpi=150)
    plt.close(fig)
    print("wrote build_latency.pdf/.png")


def draw_build_total(ax, rows, short=False):
    # Color and marker per k as in build_latency. Left axis (s, log): dashed open =
    # N x join time per peer. Right axis (ms, linear): filled points = measured
    # whole ring (bars: min..max of the three rings). short = legend labels named
    # after the axes, narrow enough for Fig. 5a (make_ipdps_fig4.py).
    sizes = sorted({r["clients"] for r in rows})
    ax2 = ax.twinx()
    for k in sorted({r["k"] for r in rows}):
        color, _ls, marker, _mfc, dx = STYLE.get(k, ("gray", ":", "s", "white", -0.12))
        rk = [r for r in rows if r["k"] == k]
        xs = [sizes.index(r["clients"]) + dx for r in rk]
        ax.plot(xs, [r["one_at_a_time_s"] for r in rk], color=color, ls="--",
                marker=marker, ms=8, mfc="white", mew=1.6, lw=2.4,
                label=(f"One at a time, $k={k}$" if short
                       else f"$N\\times$ join time, $k={k}$ (left)"))
        med = 1000 * np.array([r["ring_med_s"] for r in rk])
        err = [med - [1000 * r["ring_min_s"] for r in rk],
               1000 * np.array([r["ring_max_s"] for r in rk]) - med]
        ax2.errorbar(xs, med, yerr=err, color=color, ls="none", marker=marker, ms=9,
                     capsize=3, elinewidth=1.1,
                     label=(f"Parallel, $k={k}$" if short
                            else f"Whole ring, $k={k}$ (right)"))
    # Log left axis so the dashed lines run above the points at every size
    # (0.25 of the height at 25 clients, 0.85 at 800; points and bars <= 0.73).
    ax.set_yscale("log")
    ax.set_ylim(0.01, 30)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    ax2.set_ylim(-6, 200)
    ax2.set_yticks([0, 50, 100, 150, 200])
    ax.set_xticks(range(len(sizes)))
    ax.set_xticklabels([str(n) for n in sizes])
    ax.set_xlabel("Number of clients")
    ax.set_ylabel("One at a time (s)")
    ax2.set_ylabel("Parallel ring build (ms)")
    f4.frame(ax)
    ax.tick_params(right=False)
    ax2.tick_params(direction="in", which="both", right=True, left=False)
    h, lab = ax.get_legend_handles_labels()
    h2, lab2 = ax2.get_legend_handles_labels()
    # One column, upper left: clear of the lines' high end at 800 clients.
    ax2.legend(h2 + h, lab2 + lab, loc="upper left", ncol=1, **f4.LEG)


def fig_build_total(rows, figdir):
    fig, ax = plt.subplots(figsize=f4.FIGSIZE)
    draw_build_total(ax, rows)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(figdir, f"build_latency_total.{ext}"), bbox_inches="tight",
                    pad_inches=0.04, dpi=150)
    plt.close(fig)
    print("wrote build_latency_total.pdf/.png")


def build_rows():
    """The whole-ring rows draw_build_total draws (for make_ipdps_fig4.py's Fig. 5a)."""
    procs = load_procs()
    return summarize_build(procs, summarize(load(procs)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--figdir", default=f4.DEFAULT_FIG)
    a = ap.parse_args()
    procs = load_procs()
    rows = summarize(load(procs))
    build = summarize_build(procs, rows)
    for r in rows + build:
        print(r)
    write_csv(rows, "exp3_join.csv")
    write_csv(build, "exp3_build.csv")
    os.makedirs(a.figdir, exist_ok=True)
    fig_build_latency(rows, a.figdir)
    fig_build_total(build, a.figdir)
    print("->", os.path.abspath(a.figdir))


if __name__ == "__main__":
    main()
