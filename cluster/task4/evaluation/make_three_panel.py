"""One double-column figure with the before/after results -> figures/two_copies/.

 (a) every crash of the "before" test (seed 0), at its time, by what survived
 (b) exact state kept in the three tests (precrash, random, rvfail after the host kill)
 (c) data copied per run beyond the pull by the destination, before / during migration

(b) and (c) average the finished seeds found in results/; (b) draws a 95% CI (Student t)
only where all 3 seeds exist. The seeds used are printed.

    python evaluation/make_three_panel.py
"""
import glob
import os
import statistics as st

import matplotlib.pyplot as plt
import numpy as np

import make_before_after_figures as B
import make_task4_figures as M

ORDER = ["dht_warm", "periodic", "app_warm", "store_rv", "tcp_scp"]
NAME = {"dht_warm": "DHT-FRL", "store_rv": "Store-RV", "periodic": "Periodic",
        "tcp_scp": "CR direct", "app_warm": "CR warm"}
STUDIES = ("precrash", "random", "rvfail")
FS = 8


def seeds(study, c):
    return [s for s in (0, 1, 2) if glob.glob(os.path.join(
        M.RES, study, M.DIR.get(c, c), f"seed{s}", "*", "migration_events.csv"))]


def lost(r):
    if r.get("steps_lost") not in (None, ""):
        return int(r["steps_lost"]) / 1000
    return (float(r["train_step_pre"]) - float(r["train_step_post"])) / 1000


def exact(study, c, s):
    ev = [r for r in M.events(study, c, s) if study != "rvfail" or r["rv_down"] == "1"]
    return 100 * st.mean(r["state_exact"] == "1" for r in ev)


def gb(study, c, s):
    if c != "dht_warm":
        return float(M.extra_gb(c, s, study)[-1])
    return (B.early_mb(study, s)
            + sum(float(r["delta_mb"] or 0) for r in M.events(study, c, s))) / 1024


def panel_a(ax):
    kinds = (("Exact", "o", "#A9A9A9", 3.2, lambda v: v == 0),
             ("1 round lost", "D", "#D55E00", 4.2, lambda v: 0 < v <= 1),
             (">1 round lost", "x", "#222222", 3.2, lambda v: v > 1))
    rng = np.random.default_rng(0)
    for i, c in enumerate(ORDER):
        ev = M.events("precrash", c, 0)
        jit = rng.uniform(-0.24, 0.24, len(ev))
        for lab, mk, col, ms, ok in kinds:
            p = [(float(r["crash_clock_s"]), -i + j) for r, j in zip(ev, jit) if ok(lost(r))]
            ax.plot([x for x, _ in p], [y for _, y in p], mk, color=col, ms=ms, ls="",
                    mew=0.9 if mk == "x" else 0.3, mec=col if mk == "x" else "white",
                    label=lab if i == 0 else None, zorder=5 if mk == "D" else 3)
        if i:
            ax.axhline(-i + 0.5, color="#DDDDDD", lw=0.6)
    ax.set(xlim=(-0.5, 18.5), ylim=(-4.5, 1.15), xticks=[0, 6, 12, 18],
           yticks=[-i for i in range(5)], xlabel="Crash time in the last round (s)")
    ax.set_yticklabels([NAME[c] for c in ORDER])
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="upper center", ncol=3, frameon=False, fontsize=7, handletextpad=0.1,
              handlelength=1.0, columnspacing=0.9, borderaxespad=0.1)


def panel_b(ax):
    shift = {"dht_warm": -0.05, "periodic": 0.05, "app_warm": 0.05, "tcp_scp": -0.05,
             "store_rv": 0.0}
    end = {}
    for c in ORDER:
        v = [[exact(t, c, s) for s in seeds(t, c)] for t in STUDIES]
        m = [st.mean(x) for x in v]
        e = [M.ci(x) if len(x) == 3 else 0 for x in v]
        x = [i + shift[c] for i in range(3)]
        lo = [min(a, b) for a, b in zip(e, m)]
        hi = [min(a, 100 - b) for a, b in zip(e, m)]
        ax.errorbar(x, m, yerr=[lo, hi], color=M.COLOR[c], ls=M.LS[c], marker=M.MK[c],
                    lw=2.0 if c == "dht_warm" else 1.4, ms=5.5, mec="black", mew=0.5,
                    capsize=2, elinewidth=0.9, clip_on=False,
                    zorder=5 if c == "dht_warm" else 4)
        end[c] = m[2]
        print(f"(b) {NAME[c]:10}", " ".join(f"{t}: {a:.1f} (n={len(k)})"
                                            for t, a, k in zip(STUDIES, m, v)))
    y = 116.0
    for c in sorted(ORDER, key=lambda c: (-end[c], c != "dht_warm")):
        y = min(end[c] + (5 if end[c] > 95 else 0), y - 10.5)
        ax.text(2.17, y, NAME[c], va="center", fontsize=7.5, clip_on=False)
    ax.set(xlim=(-0.2, 2.12), ylim=(-5, 109), yticks=[0, 25, 50, 75, 100], xticks=range(3),
           ylabel="Exact state kept (%)")
    ax.set_xticklabels(["Before\nmigration", "During\nmigration", "During +\nlookup failure"],
                       fontsize=7)


def panel_c(ax):
    for i, c in enumerate(ORDER):
        for t, dy, hatch in (("precrash", 0.2, "/////"), ("random", -0.2, None)):
            v = [gb(t, c, s) for s in seeds(t, c)]
            m = st.mean(v)
            ax.barh(-i + dy, m, 0.38, fc=M.COLOR[c] if hatch is None else "white",
                    ec=M.COLOR[c], hatch=hatch, lw=0.9)
            ax.text(m + 0.35, -i + dy, "0" if m < 0.005 else f"{m:.1f}" if m >= 0.05 else f"{m:.2f}", va="center", fontsize=6.5)
            print(f"(c) {NAME[c]:10} {t}: {m:.2f} GB (n={len(v)}), rounds lost",
                  f"{st.mean(st.mean(lost(r) for r in M.events(t, c, s)) for s in seeds(t, c)):.2f}")
    for lab, h, fc in (("Before migration", "/////", "white"),
                       ("During migration", None, "#777777")):
        ax.barh([0], [0], fc=fc, ec="#777777", hatch=h, lw=0.9, label=lab)
    ax.set(xlim=(0, 21.5), ylim=(-4.5, 0.55), xticks=[0, 5, 10, 15, 20],
           yticks=[-i for i in range(5)], xlabel="Data copied per run (GB)")
    ax.set_yticklabels([NAME[c] for c in ORDER])
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower right", frameon=False, fontsize=7, handlelength=1.3, handletextpad=0.4)


def main():
    M.DIR = {"dht_warm": "dht_warm2"}
    M.OUT = os.path.join(M.OUT, "two_copies")
    done = all(len(seeds(t, c)) == 3 for t in STUDIES for c in ORDER)
    plt.rcParams.update({"font.size": FS, "axes.labelsize": FS, "xtick.labelsize": 7.5,
                         "ytick.labelsize": 7.5, "axes.linewidth": 0.7,
                         "xtick.major.width": 0.7, "ytick.major.width": 0.7,
                         "xtick.major.size": 2.5, "ytick.major.size": 2.5})
    fig, ax = plt.subplots(1, 3, figsize=(7.16, 2.05))
    fig.subplots_adjust(left=0.075, right=0.99, bottom=0.27, top=0.97)
    for a, x, w, f, cap in zip(ax, (0.075, 0.405, 0.775), (0.265, 0.205, 0.215),
                               (panel_a, panel_b, panel_c),
                               ("(a) Every crash before migration", "(b) Three crash tests",
                                "(c) Backup cost")):
        a.set_position([x, 0.27, w, 0.70])
        a.tick_params(direction="in")
        f(a)
        fig.text(x + w / 2, 0.015, cap, ha="center", fontsize=FS, fontweight="bold")
    out = os.path.join(M.OUT, "fig_three_panel.pdf" if done else "preview/fig_three_panel.pdf")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out)
    print("wrote", out, "(all 3 seeds)" if done else "(PREVIEW: some seeds missing)")


if __name__ == "__main__":
    main()
