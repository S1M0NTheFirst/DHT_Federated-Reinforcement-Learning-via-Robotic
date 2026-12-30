"""
IPDPS paper Fig. 4, Fig. 5 and Fig. 6 panels, drawn to match the task2 paper figures
(fig_v3/fig1-3): same 24 pt fonts, same canvas proportions and legend sizes, so
that at the same placed height (3.05 cm) every panel has the size and text size
of a Fig. 3 panel.
  fig4a.pdf : Exp1 training steps kept per robot vs FL round (mean over robots
              of the SAC step counter, which a lost state resets to 0)
  fig4b.pdf : Exp1 eval return after a wave, % of pre-wave
  fig4c.pdf : Exp2 lookup success vs failed peers
  fig5.pdf  : one figure for one column, two plots of the same size (FIG5 layout):
              (a) Exp3 ring build time: measured with parallel joins (right
              axis, ms) vs N x join time per peer (left, log s), k=3 and k=8
              (make_build_latency_fig.py, from the ring host logs).
              (b) Exp3 lookup and publish latency (median, IQR) and the CPU per
              op summed over all peers (exp3 stats) vs number of clients, k=3.
              fig_overlay_scale() draws (b) alone, wide, as the old fig5.pdf.
  fig5a,b   : the same two plots as separate panels for a two-column figure*
              (--panels 5w): Fig. 3/4 panel height and fonts, wider canvas, so
              two panels placed at 3.05 cm fill 	extwidth.
  fig6a,b   : Exp4 timeline: running total of the CPU time (a) and the DHT
              traffic (b) of the robot's DHT peer
              over a normal run (learner training on the same cores, robot
              and ring migrating), 1 s samples; red dotted = robot migrations
Data loading reuses make_exp1/2/3/4_figures.py unchanged.
Usage: python3 make_ipdps_fig4.py [--figdir DIR] [--panels 4a,4b,4c,5,5w,6]
                                  [--exp4-results DIR]
"""
import argparse
import glob
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

import make_exp1_figures as e1
import make_exp2_figures as e2
import make_exp3_figures as e3
import make_exp4_figures as e4

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_FIG = os.path.join(HERE, "..", "..", "..",
                           "IPDPS_Oct_2026_Light_migration_Robots", "new_fig")
FIGSIZE = (9.5, 5.3)           # tight-cropped ~635x335 bp, the size of the fig_v3 *_cropped panels
LEG = dict(fontsize=17, handlelength=1.8, handletextpad=0.5, labelspacing=0.25,
           columnspacing=1.0, borderpad=0.3, borderaxespad=0.3, frameon=False)
# Opaque legend for panels whose dotted wave lines would run through the text.
LEG_OPAQUE = dict(LEG, frameon=True, facecolor="white", edgecolor="none",
                  framealpha=1.0)
LAB = dict(e1.LAB, tcp_scp="App-CR direct")      # same names as Fig. 3
CONDS = ["dht_frl", "tcp_scp", "app_cold", "app_warm", "cold_restart"]


def frame(ax):
    ax.tick_params(direction="in", which="both", top=True, right=True)


def save(fig, figdir, name):
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, name + ".pdf"), bbox_inches="tight",
                pad_inches=0.04)
    plt.close(fig)
    print("wrote", name + ".pdf")


def wave_marker(ax):
    ax.plot([], [], color="red", lw=1.2, ls=":", label="Migration round")


def fig_steps(runs, figdir):
    # Mean (not median) over robots, so that the few robots that lose their
    # state under App-CR warm still show up in the curve.
    fig, ax = plt.subplots(figsize=FIGSIZE)
    for w in e1.waves_of(runs):
        ax.axvline(w, color="red", lw=1.2, ls=":", zorder=0)
    for c in CONDS:
        if c not in runs:
            continue
        s = e1.per_round(runs[c], "training_step")
        xs = sorted(s)
        ax.plot(xs, [np.mean(s[x]) / 1000 for x in xs], color=e1.COLOR[c],
                ls=e1.LS[c], lw=3.0 if c == "dht_frl" else 2.4, label=LAB[c],
                zorder=5 if c == "dht_frl" else 3)
    wave_marker(ax)
    ax.set_xlim(0, 150)
    ax.set_ylim(-4, 160)
    ax.set_yticks([0, 50, 100, 150])
    ax.set_xlabel("Federated learning round")
    ax.set_ylabel(r"Training steps kept ($\times10^{3}$)")
    frame(ax)
    ax.legend(loc="upper left", ncol=2, **LEG_OPAQUE)
    save(fig, figdir, "fig4a")


def fig_recovery(runs, figdir, before=3, after=20):
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ks = list(range(-before, after + 1))
    ax.axvline(0, color="red", lw=1.2, ls=":", zorder=0)
    for c in CONDS:
        if c not in runs:
            continue
        med = {x: float(np.median(v))
               for x, v in e1.per_round(runs[c], "eval_return").items()}
        rows = []
        for w in e1.waves_of({c: runs[c]}):
            if all(w + k in med for k in ks):
                pre = np.mean([med[w - d] for d in range(1, before + 1)])
                rows.append([100.0 * med[w + k] / pre for k in ks])
        if rows:
            ax.plot(ks, np.mean(rows, axis=0), color=e1.COLOR[c], ls=e1.LS[c],
                    lw=3.0 if c == "dht_frl" else 2.4, label=LAB[c],
                    zorder=5 if c == "dht_frl" else 3)
    ax.plot([], [], color="red", lw=1.2, ls=":", label="Wave start")
    ax.set_xlim(-before, after)
    ax.set_ylim(30, 235)
    ax.set_yticks([50, 100, 150, 200])
    ax.set_xlabel("Rounds since the wave began")
    ax.set_ylabel("Return (% of pre-wave)")
    frame(ax)
    ax.legend(loc="upper left", ncol=2, **LEG_OPAQUE)
    save(fig, figdir, "fig4b")


def fig_churn(rows, figdir):
    dht = e2.pick(rows, phase="churn", backend="dht")
    ks = sorted({r["ksize"] for r in dht}, key=int)
    n = dht[0]["ring_size"]
    counts = sorted({r["fail_count"] for r in dht})
    xpos = {c: i for i, c in enumerate(counts)}
    fig, ax = plt.subplots(figsize=FIGSIZE)
    rate = e2.redis_rates(rows)
    if 0 in rate and 1 in rate:
        ry = [rate[0] * (n - c) / n + rate[1] * c / n for c in counts]
        ax.plot(range(len(counts)), ry, color=e2.REDIS_GREY, ls="--", marker="D",
                ms=8, lw=2.4, label="1 server (model)")
    styles = [(e2.DHT_BLUE, "-", "o"), (e2.DHT_LIGHT, "-.", "s")]
    for (color, ls, mk), k in zip(styles, ks):
        pts = e2.churn_points(rows, k)
        x = [xpos[p[0]] for p in pts]
        y = [p[1] for p in pts]
        err = [[p[1] - p[2] for p in pts], [p[3] - p[1] for p in pts]]
        ax.errorbar(x, y, yerr=err, color=color, ls=ls, marker=mk, ms=8,
                    capsize=3, lw=3.0 if k == ks[0] else 2.4, elinewidth=1.1,
                    label=f"DHT, $k$={k}")
    ax.set_xticks(range(len(counts)))
    ax.set_xticklabels([f"{100 * c / n:.0f}%" for c in counts])
    ax.set_xlabel(f"Failed peers (of {n})")
    ax.set_ylabel("Lookup success (%)")
    ax.set_ylim(-5, 108)
    ax.set_yticks([0, 25, 50, 75, 100])
    frame(ax)
    ax.legend(loc="lower left", ncol=1, **LEG)
    save(fig, figdir, "fig4c")


def draw_overlay_scale(ax, k=3, dodge=0.07, short=False):
    # Drawn like fig4c: one black y-axis, evenly spaced sizes (each one doubles),
    # DHT blue, solid = lookup, dashed = publish (as in the exp2 figures).
    # Median and IQR of the successful ops, all trials pooled; hops and the
    # lookup success rate go in the caption/text.
    # Same ms axis, black open markers: the CPU one op costs the overlay
    # (summed over every peer, net of the control call; mean of the three
    # rings). Traffic per op and the exp4 robot numbers go in the caption.
    # short = Fig. 5b: "all peers" and "one peer each" go in the caption.
    # Returns False when there is no exp3 run for this k.
    dirs = e3.newest_runs()
    summ = [s for s in e3.summarize(e3.load(dirs)) if s["k"] == k]
    cost = {c["clients"]: c for c in e3.cost_summary(dirs) if c["k"] == k}
    if not summ:
        return False
    sizes = [s["clients"] for s in summ]
    for key, ls, mk, lw, dx, lab in (
            ("lookup", "-", "o", 3.0, -dodge, "Lookup"),
            ("publish", "--", "^", 2.4, dodge, "Publish")):
        med = np.array([s[f"{key}_med_ms"] for s in summ])
        err = [med - [s[f"{key}_p25_ms"] for s in summ],
               np.array([s[f"{key}_p75_ms"] for s in summ]) - med]
        ax.errorbar(np.arange(len(sizes)) + dx, med, yerr=err, color=e2.DHT_BLUE,
                    ls=ls, marker=mk, ms=8, capsize=3, lw=lw, elinewidth=1.1,
                    label=f"{lab} latency")
    for key, ls, mk, lw, lab in (("lookup", "-", "s", 2.4, "Lookup"),
                                 ("publish", "--", "D", 2.0, "Publish")):
        xs = [i for i, n in enumerate(sizes) if n in cost]
        ax.plot(xs, [cost[sizes[i]][f"{key}_cpu_ms"] for i in xs], color="black",
                ls=ls, marker=mk, ms=8, mfc="white", mew=1.6, lw=lw,
                label=f"{lab} CPU" if short else f"{lab} CPU, all peers")
    ax.set_xticks(range(len(sizes)))
    ax.set_xticklabels([str(n) for n in sizes])
    ax.set_xlabel("Number of clients" if short else "Number of clients (one peer each)")
    ax.set_ylabel("Time per operation (ms)")
    ax.set_ylim(-0.4, 12.6)
    ax.set_yticks([0, 2, 4, 6, 8, 10, 12])
    frame(ax)
    h, lab = ax.get_legend_handles_labels()       # latency column first
    order = sorted(range(len(lab)), key=lambda i: ("CPU" in lab[i], i))
    ax.legend([h[i] for i in order], [lab[i] for i in order],
              loc="upper left", ncol=2, **LEG)
    return True


def fig_overlay_scale(figdir, k=3, dodge=0.07):
    fig, ax = plt.subplots(figsize=FIGSIZE)
    if draw_overlay_scale(ax, k, dodge):
        save(fig, figdir, "fig5")
    else:
        plt.close(fig)


# Fig. 5: one figure, two plots side by side with plot boxes of the same size:
# (a) ring build time (make_build_latency_fig.py), (b) cost per operation.
# Canvas layout in inches; (a)'s right axis sits in the gap. Placed at
# \columnwidth, it prints at the scale of the other panels (24 pt -> ~6 pt), and
# the (a)/(b) labels at ~8 pt serif, like the subfloat captions of Fig. 3 and 4.
FIG5 = dict(w=14.0, h=5.9, left=1.55, gap=2.4, right=0.25, bottom=1.6, top=0.25)
SUBCAP = dict(fontsize=31, family=["Times New Roman", "DejaVu Serif"])


def fig5(figdir):
    import make_build_latency_fig as bl           # it imports this module
    L = FIG5
    wax = (L["w"] - L["left"] - L["gap"] - L["right"]) / 2
    hax = L["h"] - L["bottom"] - L["top"]
    fig = plt.figure(figsize=(L["w"], L["h"]))
    axes = [fig.add_axes([x / L["w"], L["bottom"] / L["h"], wax / L["w"], hax / L["h"]])
            for x in (L["left"], L["left"] + wax + L["gap"])]
    bl.draw_build_total(axes[0], bl.build_rows(), short=True)
    draw_overlay_scale(axes[1], short=True)
    for ax, lab in zip(axes, ("(a) Ring build time.", "(b) Cost per operation.")):
        x0, _y0, w, _h = ax.get_position().bounds
        fig.text(x0 + w / 2, (L["bottom"] - 1.05) / L["h"], lab, ha="center", va="top",
                 **SUBCAP)
    for ext in ("pdf", "png"):                    # fixed layout: no tight_layout
        fig.savefig(os.path.join(figdir, f"fig5.{ext}"), bbox_inches="tight",
                    pad_inches=0.04, dpi=150)
    plt.close(fig)
    print("wrote fig5.pdf/.png")


# Fig. 5 across both columns (figure*): (a) and (b) as two panels with the height
# and fonts of the Fig. 3/4 panels (5.3 in canvas, placed at 3.05 cm), but wider:
# two of them placed side by side fill 	extwidth (516 bp -> ~252 bp each, a
# tight crop of ~976x335 bp).
FIGSIZE_WIDE = FIGSIZE                  # same canvas as the Fig. 4 panels


def fig5_wide(figdir):
    import make_build_latency_fig as bl           # it imports this module
    fig, ax = plt.subplots(figsize=FIGSIZE_WIDE)
    bl.draw_build_total(ax, bl.build_rows(), short=True)
    save(fig, figdir, "fig5a")
    fig, ax = plt.subplots(figsize=FIGSIZE_WIDE)
    if draw_overlay_scale(ax, short=True):
        save(fig, figdir, "fig5b")
    else:
        plt.close(fig)


# Exp4 timeline: the robot's DHT peer over a normal run, 1 s samples.
MIG = dict(color="red", lw=1.2, ls=":")       # robot migrations, as the waves in fig4a


def peer_axes(tl):
    fig, ax = plt.subplots(figsize=FIGSIZE)
    for t in tl["migrations_min"]:
        ax.axvline(t, zorder=0, **MIG)
    ax.set_xlim(0, tl["minutes"])
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel("Time (min)")
    frame(ax)
    return fig, ax


def fig_peer_timeline(figdir, res=""):
    res = res or e4.newest_timeline()
    if not res:
        print("no exp4 timeline run: skipping fig6")
        return
    run = e4.load_timeline(res)
    s = run["samples"]
    tl = {"minutes": float(run["meta"].get("minutes", s[-1]["t_s"] / 60)),
          "migrations_min": [e["t_s"] / 60 for e in run["events"]
                             if e["who"] == "robot" and e["op"] == "put"]}
    # Running totals from t=0 (a sample covers the dt since the previous one);
    # memory, constant at ~25 MB, goes in the caption.
    t = np.array([0.0] + [r["t_s"] for r in s])
    dt = np.diff(t)
    x = t / 60
    cum = {"cpu": np.concatenate([[0], np.cumsum([r["peer_cpu_pct"] / 100 for r in s] * dt)]),
           "kb": np.concatenate([[0], np.cumsum([r["peer_kb_per_s"] for r in s] * dt)])}
    for name, key, ylabel in (("fig6a", "cpu", "Total CPU time (s)"),
                              ("fig6b", "kb", "Total traffic (KB)")):
        fig, ax = peer_axes(tl)
        y = cum[key]
        ax.plot(x, y, color=e2.DHT_BLUE, lw=3.0)
        top = y[-1] * 1.45
        ax.set_ylim(-0.04 * top, top)           # zero off the x-axis, as in fig5
        ax.set_ylabel(ylabel)
        ax.legend(handles=[Line2D([], [], color=e2.DHT_BLUE, lw=2.4,
                                  label="Robot's DHT peer"),
                           Line2D([], [], label="Robot migration", **MIG)],
                  loc="upper left", ncol=2, **LEG_OPAQUE)
        save(fig, figdir, name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--figdir", default=DEFAULT_FIG)
    ap.add_argument("--panels", default="4a,4b,4c,5,6",
                    help="which panels to (re)draw, e.g. 5 or 6 (= 6a,b)")
    ap.add_argument("--exp4-results", default="",
                    help="exp4 timeline job folder (default: the newest)")
    a = ap.parse_args()
    panels = set(a.panels.replace(",", " ").split())
    os.makedirs(a.figdir, exist_ok=True)
    if panels & {"4a", "4b"}:
        runs = e1.newest_runs(e1.DEFAULT_RES)
        if "4a" in panels:
            fig_steps(runs, a.figdir)
        if "4b" in panels:
            fig_recovery(runs, a.figdir)
    if "4c" in panels:
        ops = sorted(glob.glob(os.path.join(e2.DEFAULT_RES, "*", "exp2_ops.csv")),
                     key=os.path.getmtime)
        fig_churn(e2.load(os.path.dirname(ops[-1])), a.figdir)
    if "5" in panels:
        fig5(a.figdir)
    if "5w" in panels:
        fig5_wide(a.figdir)
    if "6" in panels:
        fig_peer_timeline(a.figdir, a.exp4_results)
    print("->", os.path.abspath(a.figdir))


if __name__ == "__main__":
    main()
