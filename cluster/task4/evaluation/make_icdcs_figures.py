"""OLD 1-copy paper panels -> <paper folder>/new_testbed/unused/. The paper uses make_paper_figures.py.

Same data, page size, fonts and colours as make_task4_figures.py, whose own output
in task4/figures/ is left alone. What differs, for print:
  - bar values carry one decimal, so 1 of 240 migrations reads 0.4, not 0;
  - the return curves show DHT-FRL and the methods that lose states; the other
    methods that keep every state would only overlap DHT-FRL (stated in the caption);
  - the handoff axis fits the data and its values have two decimals.

    python3 cluster/task4/evaluation/make_icdcs_figures.py
"""
import os
import statistics as st

import make_task4_figures as m
from matplotlib.patches import Patch

OUT = os.path.join(m.HERE, "..", "..", "..", "IPDPS_Oct_2026_Light_migration_Robots", "new_testbed", "unused")


def num(x, nd=1):
    s = f"{x:.{nd}f}"
    return s.rstrip("0").rstrip(".") if nd == 1 else s


def bars(ax, conds, ylabel, **kw):
    ax.set(xlim=(-0.6, len(conds) - 0.4), ylabel=ylabel, **kw)
    ax.set_xticks(range(len(conds)))
    ax.set_xticklabels([m.TICK[c] for c in conds], fontsize=18)
    ax.tick_params(axis="x", length=0)


def fig_state(study, name):
    fig, ax = m.new_ax()
    for i, c in enumerate(m.METHODS):
        ev = [m.events(study, c, s) for s in m.SEEDS]
        if study == "rvfail":                      # only migrations after the failure
            ev = [[r for r in e if r["rv_down"] == "1"] for e in ev]
        ex = [m.pct(e) for e in ev]
        old = [100.0 * sum(r["restored"] == "1" and r["state_exact"] != "1" for r in e) / len(e)
               for e in ev]
        a, b, h = st.mean(ex), st.mean(old), m.ci(ex)
        ax.bar(i, 100, 0.72, color="white", edgecolor="black", lw=1.2, zorder=1)
        ax.bar(i, a, 0.72, color=m.COLOR[c], edgecolor="black", lw=1.2, zorder=2)
        ax.bar(i, b, 0.72, bottom=a, color="white", edgecolor=m.COLOR[c], hatch="//", lw=1.2, zorder=2)
        if h > 0:
            ax.errorbar(i, a, yerr=[[min(h, a)], [min(h, 100 - a)]], color="black",
                        capsize=5, lw=1.8, zorder=5)
        ax.text(i, 103, num(a), ha="center", va="bottom", fontsize=20)
    bars(ax, m.METHODS, "Migrations (%)", ylim=(0, 142), yticks=[0, 25, 50, 75, 100])
    ax.legend(handles=[Patch(fc="#777777", ec="black", label="Exact state (value)"),
                       Patch(fc="white", ec="#777777", hatch="//", label="Older copy"),
                       Patch(fc="white", ec="black", label="Lost")], loc="upper center", ncol=3, **m.LEG)
    m.save(fig, name)


def fig_handoff(name):
    conds = [c for c in m.METHODS if c not in ("dht_periodic", "cold_restart")]
    hand = lambda r: (float(r["downtime_ms"]) - float(r["transfer_to_restore_ms"])
                      + float(r["policy_load_ms"] or 0)) / 1000
    fig, ax = m.new_ax()
    for i, c in enumerate(conds):
        v = [st.median(hand(r) for r in m.events("alive", c, s)) for s in m.SEEDS]
        a, h = st.mean(v), m.ci(v)
        ax.bar(i, a, 0.72, color=m.COLOR[c], edgecolor="black", lw=1.2)
        ax.errorbar(i, a, yerr=h, color="black", capsize=5, lw=1.8)
        ax.text(i, a + h + 0.05, num(a, 2), ha="center", va="bottom", fontsize=20)
    bars(ax, conds, "Median handoff (s)", ylim=(0, 2.5), yticks=[0, 0.5, 1, 1.5, 2, 2.5])
    m.save(fig, name)


def fig_copies(name):
    fig, ax = m.new_ax()
    for i, c in enumerate(m.METHODS):
        v = [m.extra_gb(c, s)[-1] for s in m.SEEDS]
        a = st.mean(v)
        ax.bar(i, a, 0.72, color=m.COLOR[c], edgecolor="black", lw=1.2)
        if a:
            ax.errorbar(i, a, yerr=m.ci(v), color="black", capsize=5, lw=1.8)
        ax.text(i, a + 0.6, num(a), ha="center", va="bottom", fontsize=20)
    bars(ax, m.METHODS, "Extra copies per run (GB)", ylim=(0, 24), yticks=[0, 5, 10, 15, 20])
    m.save(fig, name)


def main():
    os.makedirs(OUT, exist_ok=True)
    m.OUT, m.PARTIAL = OUT, ""
    fig_handoff("fig_alive_handoff")
    fig_state("random", "fig_random_state")
    fig_copies("fig_random_copies")
    m.fig_curves("failpoint", ["dht_warm", "app_warm", "tcp_scp", "app_cold", "cold_restart"],
                 "eval_return", "fig_failpoint_return", r"Eval return ($\times$10$^{3}$)",
                 (0, 4.6), [0, 1, 2, 3, 4], ncol=3)
    fig_state("rvfail", "fig_rvfail_state")
    m.fig_hosts()


if __name__ == "__main__":
    main()
