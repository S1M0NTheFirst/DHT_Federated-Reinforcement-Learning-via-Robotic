"""Figures of the final design (2 early copies, results folder dht_warm2) -> figures/two_copies/.
Same style, colours and method order as the paper panels (make_icdcs_figures.py).

  fig_before_*  the source crashes before its planned migration starts (study precrash)
  fig_random_*  it crashes just after the start
  fig_rvfail_*  as random, with 2 rendezvous hosts killed after the first wave

Every figure shows all 8 methods. DHT+Periodic, App-CR cold and Cold restart ran one seed in
precrash: no error bar or band there, and they are marked as one seed.

    python evaluation/make_before_after_figures.py
"""
import glob
import os
import re
import statistics as st

import numpy as np
from matplotlib.patches import Patch

import make_task4_figures as M

LOGS = os.path.join(M.HERE, "..", "logs")
STUDY = {"before": "precrash", "random": "random", "rvfail": "rvfail"}


MARK = True               # mark the one-seed methods in the figure (the paper says it in the captions)


def early_mb(study: str, seed: int) -> float:
    """MB of ALL early copies of one dht_warm2 run. The events table keeps only the last
    copy before each migration, so this sums the runner's log lines."""
    total, sets = 0.0, 0
    stamp = os.path.basename(glob.glob(os.path.join(
        M.RES, study, "dht_warm2", f"seed{seed}", "*"))[0])
    for path in glob.glob(os.path.join(LOGS, study, "*dht_warm2*", stamp, "runner.log")):
        on = False
        for line in open(path, encoding="utf-8", errors="replace"):
            if "runner start" in line or "runner exited" in line:
                on = f"dht_warm2 seed {seed}] runner start" in line
            m = re.search(r"early copies \(round \d+\) on .*: ([\d.]+) MB", line) if on else None
            if m:
                total, sets = total + float(m[1]), sets + 1
    assert sets >= 100, f"{study} seed {seed}: only {sets} early copies in the log"
    return total


def seeds(study, c):
    return [s for s in M.SEEDS if glob.glob(os.path.join(
        M.RES, study, M.DIR.get(c, c), f"seed{s}", "*", "migration_events.csv"))]


def counted(study, c, s):
    """rvfail: only the migrations after the lookup hosts failed."""
    return [r for r in M.events(study, c, s) if study != "rvfail" or r["rv_down"] == "1"]


def num(x, nd=1):
    if 0 < x < 0.05:
        return f"{x:.2f}"
    t = f"{x:.{nd}f}"
    return t.rstrip("0").rstrip(".") if nd == 1 else t


def bar_axes(study, ylabel, **kw):
    fig, ax = M.new_ax()
    one = [MARK and len(seeds(study, c)) == 1 for c in M.ALL]
    ax.set(xlim=(-0.6, len(M.ALL) - 0.4), ylabel=ylabel, **kw)
    ax.set_xticks(range(len(M.ALL)))
    ax.set_xticklabels([M.TICK[c] + ("*" if o else "") for c, o in zip(M.ALL, one)], fontsize=18)
    ax.tick_params(axis="x", length=0)
    if any(one):
        fig.text(0.004, 0.02, "* 1 seed", fontsize=15)
    return fig, ax


def fig_state(study, name):
    fig, ax = bar_axes(study, "Migrations (%)", ylim=(0, 142), yticks=[0, 25, 50, 75, 100])
    for i, c in enumerate(M.ALL):
        ev = [counted(study, c, s) for s in seeds(study, c)]
        ex = [M.pct(e) for e in ev]
        old = [100.0 * sum(r["restored"] == "1" and r["state_exact"] != "1" for r in e) / len(e)
               for e in ev]
        a, b, h = st.mean(ex), st.mean(old), M.ci(ex)
        ax.bar(i, 100, 0.72, color="white", edgecolor="black", lw=1.2, zorder=1)
        ax.bar(i, a, 0.72, color=M.COLOR[c], edgecolor="black", lw=1.2, zorder=2)
        ax.bar(i, b, 0.72, bottom=a, color="white", edgecolor=M.COLOR[c], hatch="//", lw=1.2, zorder=2)
        if h > 0:
            ax.errorbar(i, a, yerr=[[min(h, a)], [min(h, 100 - a)]], color="black", capsize=5,
                        lw=1.8, zorder=5)
        ax.text(i, 103, num(a), ha="center", va="bottom", fontsize=20)
    ax.legend(handles=[Patch(fc="#777777", ec="black", label="Exact state (value)"),
                       Patch(fc="white", ec="#777777", hatch="//", label="Older copy"),
                       Patch(fc="white", ec="black", label="Lost")], loc="upper center", ncol=3, **M.LEG)
    M.save(fig, name)


def fig_three_tests(name):
    """State kept in the three tests, all methods; same height and fonts as the other panels."""
    w = 18.2
    fig, ax = M.plt.subplots(figsize=(w, M.SIZE[1]))
    fig.subplots_adjust(left=0.145 * M.SIZE[0] / w, right=1 - 0.035 * M.SIZE[0] / w,
                        bottom=M.BOX["bottom"] - 0.06, top=M.BOX["top"])
    ax.tick_params(direction="in", which="both", top=True, right=True)
    for g, study in enumerate(("precrash", "random", "rvfail")):
        for i, c in enumerate(M.ALL):
            ev = [counted(study, c, s) for s in seeds(study, c)]
            ex = [M.pct(e) for e in ev]
            old = st.mean(100.0 * sum(r["restored"] == "1" and r["state_exact"] != "1" for r in e)
                          / len(e) for e in ev)
            a, h, x = st.mean(ex), M.ci(ex), 9 * g + i
            ax.bar(x, a, 0.86, color=M.COLOR[c], edgecolor="black", lw=1.2, zorder=2,
                   label=M.LAB[c] if g == 0 else None)
            if old:
                ax.bar(x, old, 0.86, bottom=a, color="white", edgecolor=M.COLOR[c], hatch="//",
                       lw=1.2, zorder=2)
            if h > 0:
                ax.errorbar(x, a, yerr=[[min(h, a)], [min(h, 100 - a)]], color="black", capsize=4,
                            lw=1.6, zorder=5)
            top = max(a + old, min(a + h, 100))
            ax.text(x, top + 2, num(a), ha="center", va="bottom", fontsize=18)
            print(study, c, len(ev), "seeds  exact", round(a, 1), "older", round(old, 1))
    ax.set(xlim=(-0.9, 25.9), ylim=(0, 152), yticks=[0, 25, 50, 75, 100], ylabel="Exact state kept (%)",
           xticks=[3.5, 12.5, 21.5])
    ax.set_xticklabels(["Crash before migration", "Crash during migration",
                        "During + rendezvous failure"])
    ax.tick_params(axis="x", length=0)
    for x in (8, 17):
        ax.axvline(x, color="#999999", lw=1, zorder=0)
    han, lab = ax.get_legend_handles_labels()
    han.append(Patch(fc="white", ec="#777777", hatch="//")), lab.append("Older copy")
    order = [0, 5, 1, 6, 2, 7, 3, 8, 4]             # fill the two rows left to right
    ax.legend([han[k] for k in order], [lab[k] for k in order], loc="upper center", ncol=5,
              **{**M.LEG, "columnspacing": 1.6}, fontsize=18)
    M.save(fig, name)


def fig_value(study, name, f, ylabel, nd, gap, **kw):
    """One bar per method: mean of f(method, seed) with its 95% CI."""
    fig, ax = bar_axes(study, ylabel, **kw)
    for i, c in enumerate(M.ALL):
        v = [float(f(c, s)) for s in seeds(study, c)]
        a, h = st.mean(v), M.ci(v)
        ax.bar(i, a, 0.72, color=M.COLOR[c], edgecolor="black", lw=1.2)
        if h > 0 and a > 0.05:
            ax.errorbar(i, a, yerr=[[min(h, a)], [h]], color="black", capsize=5, lw=1.8)
        ax.text(i, a + h + gap, num(a, nd), ha="center", va="bottom", fontsize=20)
    M.save(fig, name)


def handoff(study, c, s):
    """Median downtime (s) without the restart of the program, as in fig_alive_handoff."""
    return st.median((float(r["downtime_ms"]) - float(r["transfer_to_restore_ms"])
                      + float(r["policy_load_ms"] or 0)) / 1000 for r in counted(study, c, s))


def fig_curves(study, name, col, ylabel, top, yticks, conds=None):
    """M.fig_curves with each method's own seeds and short names."""
    base, lab, seeds_all = M.curve, dict(M.LAB), M.SEEDS

    def curve(st_, c, col_):
        M.SEEDS = tuple(seeds(st_, c))
        try:
            return base(st_, c, col_)
        finally:
            M.SEEDS = seeds_all
    leg, ls = dict(M.LEG), dict(M.LS)
    if col == "eval_return":                        # the lines do not lie on top of each other here
        M.LS["periodic"], M.LS["dht_periodic"] = (0, (4, 1.2)), (0, (1.8, 0.9))
    if not conds:
        M.LEG.update(fontsize={"precrash": 15.5, "random": 16, "rvfail": 14}[study], columnspacing=0.8)
    M.curve = curve
    M.LAB = {c: v.replace("App-CR", "CR") + (" (1 seed)" if MARK and c in M.ALL and len(seeds(study, c)) == 1
                                             else "") for c, v in lab.items()}
    try:
        M.fig_curves(study, conds or M.ALL, col, name, ylabel, (-0.018 * top if col == "training_step" else 0, top),
                     yticks, ncol=3 if study == "precrash" else 4)
    finally:
        M.curve, M.LAB = base, lab
        M.LEG.clear()
        M.LEG.update(leg)
        M.LS.update(ls)


def setup():
    M.ALL = list(M.METHODS)                         # the 8 methods, in the paper's order
    M.DIR = {"dht_warm": "dht_warm2"}
    M.LS["periodic"], M.LS["dht_periodic"] = (0, (2.5, 5.5)), (4, (2.5, 5.5))    # take turns on top of DHT-FRL
    base_gb = M.extra_gb

    def extra_gb(cond, seed, study="random"):
        if cond != "dht_warm":
            return base_gb(cond, seed, study)
        delta = sum(float(r["delta_mb"] or 0) for r in M.events(study, cond, seed))
        return np.array([(early_mb(study, seed) + delta) / 1024])
    M.extra_gb = extra_gb


def copies(study, name):
    fig_value(study, name, lambda c, s: M.extra_gb(c, s, study)[-1],
              "Extra copies per run (GB)", 1, 0.4, ylim=(0, 24), yticks=[0, 5, 10, 15, 20])


def copies_two(name):
    """Extra copies per run, crash before (hatched) and during (solid) the migration."""
    fig, ax = bar_axes("precrash", "Extra copies per run (GB)", ylim=(0, 29), yticks=[0, 5, 10, 15, 20])
    for i, c in enumerate(M.ALL):
        both = []
        for k, study in enumerate(("precrash", "random")):
            v = [float(M.extra_gb(c, s, study)[-1]) for s in seeds(study, c)]
            a, h, x = st.mean(v), M.ci(v), i + (k - 0.5) * 0.42
            both.append((a, h, x))
            ax.bar(x, a, 0.42, color="white" if k == 0 else M.COLOR[c], hatch="//" if k == 0 else None,
                   edgecolor=M.COLOR[c], lw=1.2, zorder=2)
            ax.bar(x, a, 0.42, color="none", edgecolor="black", lw=1.2, zorder=3)
            if h > 0 and a > 0.05:
                ax.errorbar(x, a, yerr=[[min(h, a)], [h]], color="black", capsize=3, lw=1.5, zorder=4)
            print(study, c, len(v), "seeds", round(a, 2), "GB  ci", round(h, 2))
        if max(b[0] for b in both) == 0:
            ax.text(i, 0.4, "0", ha="center", va="bottom", fontsize=19)
            continue
        for a, h, x in both:
            ax.text(x, a + h + 0.5, num(a), ha="center", va="bottom", fontsize=19, rotation=90)
    ax.legend(handles=[Patch(fc="white", ec="#555555", hatch="//", label="Crash before"),
                       Patch(fc="#777777", ec="black", label="Crash during")], loc="upper center", ncol=2,
              **{**M.LEG, "columnspacing": 1.6}, fontsize=19)
    M.save(fig, name)


SMALL = {"font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
         "axes.linewidth": 0.6, "hatch.linewidth": 0.5, "xtick.major.width": 0.5,
         "ytick.major.width": 0.5, "ytick.major.size": 2}
NAME = {**{c: v.replace("App-CR", "CR") for c, v in M.LAB.items()}, "dht_periodic": "DHT+Per."}


def small_ax(ylabel, **kw):
    """One of four panels in a page-wide row, drawn at its printed size (no scaling in the paper)."""
    fig, ax = M.plt.subplots(figsize=(1.77, 1.45))
    fig.subplots_adjust(left=0.2, right=0.985, bottom=0.275, top=0.975)
    ax.set(xlim=(-0.65, len(M.ALL) - 0.35), ylabel=ylabel, **kw)
    ax.yaxis.labelpad = 1.5
    ax.set_xticks(range(len(M.ALL)))
    ax.set_xticklabels([NAME[c] for c in M.ALL], rotation=45, ha="right", va="top",
                       rotation_mode="anchor")
    ax.tick_params(axis="x", length=0, pad=2.5)
    ax.tick_params(axis="y", direction="in", right=True, pad=2)
    return fig, ax


def kept_panel(study, name):
    """State kept in one crash test, all methods: exact (solid) and older copy (hatched)."""
    with M.plt.rc_context(SMALL):
        fig, ax = small_ax("Exact state kept (%)", ylim=(0, 118), yticks=[0, 25, 50, 75, 100])
        for i, c in enumerate(M.ALL):
            ev = [counted(study, c, s) for s in seeds(study, c)]
            ex = [M.pct(e) for e in ev]
            old = st.mean(100.0 * sum(r["restored"] == "1" and r["state_exact"] != "1" for r in e)
                          / len(e) for e in ev)
            a, h = st.mean(ex), M.ci(ex)
            ax.bar(i, a, 0.76, color=M.COLOR[c], edgecolor="black", lw=0.5, zorder=2)
            if old:
                ax.bar(i, old, 0.76, bottom=a, color="white", edgecolor=M.COLOR[c], hatch="////",
                       lw=0.5, zorder=2)
            if h > 0:
                ax.errorbar(i, a, yerr=[[min(h, a)], [min(h, 100 - a)]], color="black", capsize=1.5,
                            lw=0.7, capthick=0.7, zorder=5)
            ax.text(i, max(a + old, min(a + h, 100)) + 2, num(a), ha="center", va="bottom", fontsize=5.7)
            print(study, c, len(ev), "seeds  exact", round(a, 1), "older", round(old, 1))
        M.save(fig, name)


def copies_panel(name):
    """copies_two in the size and style of kept_panel."""
    with M.plt.rc_context(SMALL):
        fig, ax = small_ax("Extra copies (GB)", ylim=(0, 29), yticks=[0, 5, 10, 15, 20])
        for i, c in enumerate(M.ALL):
            both = []
            for k, study in enumerate(("precrash", "random")):
                v = [float(M.extra_gb(c, s, study)[-1]) for s in seeds(study, c)]
                a, h, x = st.mean(v), M.ci(v), i + (k - 0.5) * 0.42
                both.append((a, h, x))
                ax.bar(x, a, 0.42, color="white" if k == 0 else M.COLOR[c],
                       hatch="////" if k == 0 else None, edgecolor=M.COLOR[c], lw=0.5, zorder=2)
                ax.bar(x, a, 0.42, color="none", edgecolor="black", lw=0.5, zorder=3)
                if h > 0 and a > 0.05:
                    ax.errorbar(x, a, yerr=[[min(h, a)], [h]], color="black", capsize=1, lw=0.6,
                                capthick=0.6, zorder=4)
                print(study, c, len(v), "seeds", round(a, 2), "GB  ci", round(h, 2))
            if max(b[0] for b in both) == 0:
                ax.text(i, 0.4, "0", ha="center", va="bottom", fontsize=6)
                continue
            for a, h, x in both:
                ax.text(x, a + h + 0.6, num(a), ha="center", va="bottom", fontsize=6, rotation=90)
        ax.legend(handles=[Patch(fc="white", ec="#555555", hatch="////", lw=0.5, label="Before"),
                           Patch(fc="#777777", ec="black", lw=0.5, label="During")],
                  loc="upper center", ncol=2, **{**M.LEG, "borderpad": 0.1}, fontsize=6.5)
        M.save(fig, name)


def main():
    setup()
    M.OUT = os.path.join(M.OUT, "two_copies")
    os.makedirs(M.OUT, exist_ok=True)
    fig_three_tests("fig_three_tests")
    copies_two("fig_before_during_copies")
    for name, study in STUDY.items():
        fig_state(study, f"fig_{name}_state")
        fig_curves(study, f"fig_{name}_steps", "training_step", r"Training steps ($\times$10$^{3}$)",
                   230, [0, 50, 100, 150, 200])
        fig_curves(study, f"fig_{name}_return", "eval_return", r"Eval return ($\times$10$^{3}$)",
                   5.6, [0, 1, 2, 3, 4, 5])
        copies(study, f"fig_{name}_copies")
        if name != "before":                       # there the crash is not in the handoff
            top = 3 if name == "random" else 6
            fig_value(study, f"fig_{name}_handoff", lambda c, s: handoff(study, c, s),
                      "Median handoff (s)", 2, 0.02 * top, ylim=(0, top), yticks=range(top + 1))


if __name__ == "__main__":
    main()
