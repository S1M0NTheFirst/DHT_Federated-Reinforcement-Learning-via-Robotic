"""
Exp3 figure (same look as make_exp2_figures.py), PDF only.
  exp3_overlay_scale_k<k> : overlay cost vs number of clients in one Kademlia
                       ring (one peer per client), one figure per ksize.
                       Left axis: median lookup and publish latency, error
                       bars = IQR over every op of every trial. Right axis,
                       grey bars: mean hops per successful lookup.
Also prints a per-size table and writes it to <figdir>/exp3_summary.csv, and,
for runs with exp3_stats.csv, the overlay's runtime cost (messages, KB and CPU
per publish/lookup, idle CPU, memory per peer) to <figdir>/exp3_cost.csv.
The IPDPS panel (new_fig/fig4d.pdf) is drawn by make_ipdps_fig4.py from the
same summary and fig_scale().
Usage: python3 make_exp3_figures.py [--results DIR [DIR ...]] [--figdir DIR]
       Default: for each ksize, the newest job under results/exp3_overlay_scale.
       Several --results folders are merged (e.g. a rerun of one size).
"""
import argparse
import csv
import glob
import os
import statistics as st

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import NullLocator

FS = 24
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "svg.fonttype": "none", "pdf.fonttype": 42,
    "font.size": FS, "axes.titlesize": FS, "axes.labelsize": FS,
    "xtick.labelsize": FS, "ytick.labelsize": FS, "legend.fontsize": FS - 2,
    "figure.titlesize": FS,
    "axes.spines.right": True, "axes.spines.top": True,
    "axes.linewidth": 1.1, "legend.frameon": True,
    "lines.linewidth": 2.6,
})

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_RES = os.path.join(HERE, "..", "results", "exp3_overlay_scale")
DEFAULT_FIG = os.path.join(HERE, "figures")

DHT_BLUE = "#0072B2"      # DHT-FRL blue, as in the task2/exp2 figures
HOPS_GREY = "#C8C8C8"     # hop bars, kept light so the latency lines read first
AXIS_GREY = "#555555"     # right-axis ink, matching the bars
LEG = dict(fontsize=15, handlelength=1.8, handletextpad=0.5, labelspacing=0.28,
           borderpad=0.3, frameon=False)
BAR_HALF = 2 ** 0.22      # bar half-width on the log2 axis (one size step = x2)


def newest_runs():
    """Newest job folder for each ksize, so a later k=8 job does not hide k=3."""
    newest = {}
    for path in sorted(glob.glob(os.path.join(DEFAULT_RES, "*", "exp3_ops.csv")),
                       key=os.path.getmtime):
        with open(path) as f:
            for k in {r["ksize"] for r in csv.DictReader(f)}:
                newest[k] = os.path.dirname(path)
    return sorted(set(newest.values()))


def load(dirs):
    rows = []
    for d in dirs:
        for r in csv.DictReader(open(os.path.join(d, "exp3_ops.csv"))):
            r["ms"] = float(r["ms"])
            for k in ("ok", "ksize", "ring_size", "trial", "rpcs", "rounds",
                      "timeouts"):
                r[k] = int(r[k]) if r[k] not in ("", None) else 0
            rows.append(r)
    return rows


def summarize(rows):
    """One dict per (ksize, ring size); ops of all trials pooled."""
    out = []
    for k, n in sorted({(r["ksize"], r["ring_size"]) for r in rows}):
        kn = [r for r in rows if r["ksize"] == k and r["ring_size"] == n]
        s = {"k": k, "clients": n, "trials": len({r["trial"] for r in kn})}
        for op, name in (("get", "lookup"), ("put", "publish")):
            sel = [r for r in kn if r["op"] == op]
            ok = [r for r in sel if r["ok"]]
            ms = [r["ms"] for r in ok]
            s[f"{name}_ops"] = len(sel)
            s[f"{name}_ok_pct"] = 100.0 * len(ok) / len(sel) if sel else np.nan
            for q, tag in ((25, "p25"), (50, "med"), (75, "p75"), (95, "p95")):
                s[f"{name}_{tag}_ms"] = float(np.percentile(ms, q)) if ms else np.nan
            s[f"{name}_hops_mean"] = st.mean(r["rounds"] for r in ok) if ok else np.nan
            s[f"{name}_rpcs_mean"] = st.mean(r["rpcs"] for r in ok) if ok else np.nan
        out.append(s)
    return out


def log2_sizes_axis(ax, sizes):
    ax.set_xscale("log", base=2)
    ax.set_xticks(sizes)
    ax.set_xticklabels([str(s) for s in sizes])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlim(sizes[0] / 1.4, sizes[-1] * 1.4)


def save(fig, figdir, name):
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.2196, top=0.914)
    fig.savefig(os.path.join(figdir, f"{name}.pdf"))
    plt.close(fig)
    print("wrote", name + ".pdf")


def fig_scale(summ, figdir, name, figsize=(9.4, 4.2), leg=LEG, save_fn=save):
    """Latency lines (left axis) over hop bars (right axis), one ksize."""
    sizes = [s["clients"] for s in summ]
    if not sizes:
        return
    fig, ax = plt.subplots(figsize=figsize)
    axh = ax.twinx()
    # Draw the latency axes above the hop bars.
    ax.set_zorder(axh.get_zorder() + 1)
    ax.patch.set_visible(False)

    hops = [s["lookup_hops_mean"] for s in summ]
    axh.bar([n / BAR_HALF for n in sizes], hops, align="edge",
            width=[n * BAR_HALF - n / BAR_HALF for n in sizes],
            color=HOPS_GREY, linewidth=0)
    axh.set_ylim(0, np.nanmax(hops) * 2.0)   # bars fill the lower half
    axh.set_ylabel("Hops per lookup", color=AXIS_GREY)
    axh.tick_params(axis="y", direction="in", colors=AXIS_GREY)

    top = 0.0
    for key, ls, mk, lw in (("lookup", "-", "o", 3.0), ("publish", "--", "^", 2.4)):
        med = np.array([s[f"{key}_med_ms"] for s in summ])
        err = [med - [s[f"{key}_p25_ms"] for s in summ],
               np.array([s[f"{key}_p75_ms"] for s in summ]) - med]
        ax.errorbar(sizes, med, yerr=err, color=DHT_BLUE, ls=ls, marker=mk,
                    ms=8, capsize=3, lw=lw, elinewidth=1.1)
        top = max(top, np.nanmax(med + err[1]))
    log2_sizes_axis(ax, sizes)
    ax.set_xlabel("Number of clients")
    ax.set_ylabel("Latency (ms)", color=DHT_BLUE)
    ax.tick_params(axis="y", colors=DHT_BLUE)
    ax.tick_params(direction="in", which="both", top=True, right=False)
    ax.set_ylim(0, top * 1.6)                # headroom for the legend

    handles = [Line2D([], [], color=DHT_BLUE, ls="-", marker="o", ms=8, lw=3.0,
                      label="Lookup latency"),
               Line2D([], [], color=DHT_BLUE, ls="--", marker="^", ms=8, lw=2.4,
                      label="Publish latency"),
               Patch(color=HOPS_GREY, label="Hops per lookup")]
    ax.legend(handles=handles, loc="upper left", **leg)
    save_fn(fig, figdir, name)


def print_summary(summ, figdir):
    print("\n--- exp3: successful ops, pooled over trials ---")
    for s in summ:
        print(f"k={s['k']} N={s['clients']:4d} ({s['trials']} trial(s)): "
              f"lookup med {s['lookup_med_ms']:.2f} p95 {s['lookup_p95_ms']:.2f} ms "
              f"({s['lookup_ok_pct']:.1f}% ok, hops {s['lookup_hops_mean']:.2f}, "
              f"rpcs {s['lookup_rpcs_mean']:.1f}) | "
              f"publish med {s['publish_med_ms']:.2f} p95 {s['publish_p95_ms']:.2f} ms "
              f"({s['publish_ok_pct']:.1f}% ok)")
    path = os.path.join(figdir, "exp3_summary.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0]))
        w.writeheader()
        for s in summ:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v)
                        for k, v in s.items()})
    print("wrote", os.path.basename(path))


def cost_summary(dirs):
    """Runtime cost per (ksize, ring size) from exp3_stats.csv: counter deltas
    summed over every ring process between phase snapshots, per ring, then
    averaged over trials. Messages and bytes are counted once, at the sender
    (UDP payload, no headers); CPU per op is net of the benchmark's control
    call (the after_ctrl phase)."""
    snaps = {}
    for d in dirs:
        path = os.path.join(d, "exp3_stats.csv")
        if not os.path.exists(path):
            continue
        for r in csv.DictReader(open(path)):
            key = (int(r["ksize"]), int(r["ring_size"]), d, int(r["trial"]))
            ph = snaps.setdefault(key, {}).setdefault(
                r["phase"], {"cpu": 0.0, "msgs": 0, "bytes": 0, "t": [],
                             "rss": [], "peers": 0, "contacts": 0, "ops": 0})
            ph["cpu"] += float(r["cpu_s"])
            ph["msgs"] += int(r["tx_msgs"])
            ph["bytes"] += int(r["tx_bytes"])
            ph["t"].append(float(r["t"]))
            ph["rss"].append(int(r["rss_kb"]) / 1024 / max(1, int(r["peers"])))
            ph["peers"] += int(r["peers"])
            ph["contacts"] += int(r["contacts"])
            ph["ops"] = int(r["ops"])
    rings = {}
    for (k, n, _d, _t), ph in snaps.items():
        if not all(p in ph for p in ("start", "after_put", "after_get",
                                     "after_idle", "after_ctrl")):
            continue
        ops = max(1, ph["after_put"]["ops"])

        def delta(a, b, f):
            return ph[b][f] - ph[a][f]

        ctrl = delta("after_idle", "after_ctrl", "cpu") / ops
        idle_s = st.mean(ph["after_idle"]["t"]) - st.mean(ph["after_get"]["t"])
        c = {}
        for name, a, b in (("publish", "start", "after_put"),
                           ("lookup", "after_put", "after_get")):
            c[f"{name}_msgs"] = delta(a, b, "msgs") / ops
            c[f"{name}_kb"] = delta(a, b, "bytes") / ops / 1024
            c[f"{name}_cpu_ms"] = 1000 * (delta(a, b, "cpu") / ops - ctrl)
        c["idle_core_pct_per_peer"] = (100 * delta("after_get", "after_idle", "cpu")
                                       / max(1e-9, idle_s) / n)
        c["idle_msgs_per_peer_s"] = (delta("after_get", "after_idle", "msgs")
                                     / max(1e-9, idle_s) / n)
        c["rss_mb_per_peer"] = st.median(ph["after_ctrl"]["rss"])
        c["contacts_per_peer"] = ph["after_ctrl"]["contacts"] / max(1, ph["after_ctrl"]["peers"])
        rings.setdefault((k, n), []).append(c)
    out = []
    for (k, n), cs in sorted(rings.items()):
        s = {"k": k, "clients": n, "trials": len(cs)}
        for f in cs[0]:
            s[f] = st.mean(c[f] for c in cs)
        # A migration = one publish (r-id) + two lookups (r-id, round_hash).
        s["migration_kb"] = s["publish_kb"] + 2 * s["lookup_kb"]
        out.append(s)
    return out


def print_cost(cost, figdir):
    if not cost:
        print("\n(no exp3_stats.csv: runtime cost not measured in these runs)")
        return
    print("\n--- exp3 runtime cost (mean over trials; msgs/KB/CPU summed over "
          "all peers per op) ---")
    for s in cost:
        print(f"k={s['k']} N={s['clients']:4d}: publish {s['publish_msgs']:.1f} msgs "
              f"{s['publish_kb']:.2f} KB {s['publish_cpu_ms']:.2f} ms CPU | lookup "
              f"{s['lookup_msgs']:.1f} msgs {s['lookup_kb']:.2f} KB "
              f"{s['lookup_cpu_ms']:.2f} ms CPU | migration {s['migration_kb']:.2f} KB"
              f" | idle {s['idle_core_pct_per_peer']:.3f}% core/peer, "
              f"{s['idle_msgs_per_peer_s']:.3f} msgs/s/peer | "
              f"{s['rss_mb_per_peer']:.1f} MB/peer (amortized), "
              f"{s['contacts_per_peer']:.1f} contacts/peer")
    path = os.path.join(figdir, "exp3_cost.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cost[0]))
        w.writeheader()
        for s in cost:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v)
                        for k, v in s.items()})
    print("wrote", os.path.basename(path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="*", default=[],
                    help="folder(s) with exp3_ops.csv (default: newest job per "
                         "ksize under task3/results/exp3_overlay_scale)")
    ap.add_argument("--figdir", default=DEFAULT_FIG)
    a = ap.parse_args()
    res = a.results or newest_runs()
    if not res:
        raise SystemExit(f"no exp3_ops.csv under {DEFAULT_RES}")
    os.makedirs(a.figdir, exist_ok=True)
    print("results:", *res)
    summ = summarize(load(res))
    for k in sorted({s["k"] for s in summ}):
        fig_scale([s for s in summ if s["k"] == k], a.figdir,
                  f"exp3_overlay_scale_k{k}")
    print_summary(summ, a.figdir)
    print_cost(cost_summary(res), a.figdir)
    print("\n->", a.figdir)


if __name__ == "__main__":
    main()
