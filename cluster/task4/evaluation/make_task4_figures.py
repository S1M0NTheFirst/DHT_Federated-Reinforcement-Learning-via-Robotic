"""Task4 paper figures (PDF only) -> cluster/task4/figures/.

figures/*.pdf show the same 8 methods in the same order: DHT-FRL (dht_warm: early
copies + host-diverse records) and the 7 baselines. The first DHT design (dht_frl) is
archived in cluster/_archive/old_design_results/task4_first_dht_design/, not drawn. Panels whose study was not run for all of them go to
figures/partial_baselines/. A study is drawn once dht_warm has all 3 seeds.

Every panel has the same page size, axes box, 24 pt Arial and method colours as
the IPDPS panels (task3/evaluation/make_ipdps_fig4.py), so all can be placed at
height=3.05cm next to each other. Values are read from task4/results; error
bars are 95% CIs over the 3 seeds (Student t), shaded bands are the seed range.

    python3 cluster/task4/evaluation/make_task4_figures.py
"""
import collections
import csv
import glob
import json
import os
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
OUT = os.path.join(HERE, "..", "figures")
FS, SEEDS, T3 = 24, (0, 1, 2), 4.303
SIZE = (8.86, 4.65)
BOX = dict(left=0.145, right=0.965, bottom=0.185, top=0.965)
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial"], "pdf.fonttype": 42,
    "font.size": FS, "axes.labelsize": FS, "xtick.labelsize": FS, "ytick.labelsize": FS,
    "legend.fontsize": 17, "axes.linewidth": 1.2, "hatch.linewidth": 1.5,
    "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial"})
COLOR = {"dht_warm": "#0072B2", "store_rv": "#CC79A7", "periodic": "#8C564B",
         "dht_periodic": "#56B4E9", "tcp_scp": "#E69F00", "app_cold": "#009E73",
         "app_warm": "#9467BD", "cold_restart": "#D55E00", "central": "#555555"}
LAB = {"dht_warm": "DHT-FRL", "store_rv": "Store-RV", "periodic": "Periodic",
       "dht_periodic": "DHT+Periodic", "tcp_scp": "App-CR direct", "app_cold": "App-CR cold",
       "app_warm": "App-CR warm", "cold_restart": "Cold restart", "central": "Central server"}
TICK = {"dht_warm": "DHT-\nFRL", "store_rv": "Store-\nRV", "periodic": "Peri-\nodic",
        "dht_periodic": "DHT+\nPer.", "tcp_scp": "CR\ndirect", "app_cold": "CR\ncold",
        "app_warm": "CR\nwarm", "cold_restart": "Cold\nrestart"}
LS = {"dht_warm": "-", "store_rv": "--", "periodic": ":", "dht_periodic": (0, (6, 2, 1, 2)), "tcp_scp": "--",
      "app_cold": "-.", "app_warm": "-.", "cold_restart": ":", "central": "-."}
MK = {"dht_warm": "o", "store_rv": "s", "periodic": "D", "dht_periodic": "P", "tcp_scp": "^",
      "app_cold": "v", "app_warm": "X", "cold_restart": "*", "central": "^"}
LEG = dict(handlelength=1.8, handletextpad=0.5, labelspacing=0.25, columnspacing=1.0,
           borderpad=0.3, borderaxespad=0.3, frameon=True, facecolor="white",
           edgecolor="none", framealpha=1.0)
METHODS = ["dht_warm", "store_rv", "periodic", "dht_periodic", "tcp_scp", "app_cold",
        "app_warm", "cold_restart"]
PARTIAL = "partial_baselines/"
DIR = {}                  # method -> results folder, if not its own name


def rows(study, cond, seed, name):
    p = sorted(glob.glob(os.path.join(RES, study, DIR.get(cond, cond), f"seed{seed}", "*", name)))
    with open(p[-1], newline="") as f:
        return list(csv.DictReader(f))


def events(study, cond, seed):
    return rows(study, cond, seed, "migration_events.csv")


def ci(xs):
    if len(xs) < 2:
        return 0.0
    return T3 * st.stdev([float(x) for x in xs]) / len(xs) ** 0.5


def pct(ev, col="state_exact"):
    return 100.0 * sum(r[col] == "1" for r in ev) / len(ev)


def new_ax():
    fig, ax = plt.subplots(figsize=SIZE)
    fig.subplots_adjust(**BOX)
    ax.tick_params(direction="in", which="both", top=True, right=True)
    return fig, ax


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    plt.close(fig)
    print("wrote", name + ".pdf")


def curve(study, cond, col):
    """Fleet mean of `col` per round: x, seed mean, seed min, seed max."""
    per = []
    for s in SEEDS:
        b = collections.defaultdict(list)
        for r in rows(study, cond, s, "task_logs.csv"):
            b[int(float(r["fl_round"]))].append(float(r[col] or 0))
        per.append({k: st.mean(v) for k, v in b.items()})
    xs = sorted(set.intersection(*map(set, per)))
    m = np.array([[p[x] for x in xs] for p in per]) / 1000
    if col == "eval_return":                       # 5-round moving average
        m = np.array([np.convolve(np.pad(y, 2, mode="edge"), np.ones(5) / 5, "valid") for y in m])
    return np.array(xs), m.mean(0), m.min(0), m.max(0)


def fig_curves(study, conds, col, name, ylabel, ylim, yticks, ncol=3):
    fig, ax = new_ax()
    for w in sorted({int(float(r["fl_round"])) for r in events(study, "dht_warm", 0)
                     if int(r["migration_index"]) >= 0 and r["robot_id"] == "robot_000"}):
        ax.axvline(w, color="red", lw=1.2, ls=":", zorder=0)
    for c in conds:
        x, m, lo, hi = curve(study, c, col)
        top = c == "dht_warm"
        ax.fill_between(x, lo, hi, color=COLOR[c], alpha=0.13, lw=0, zorder=1)
        ax.plot(x, m, color=COLOR[c], ls=LS[c], lw=4.2 if top else 2.6, label=LAB[c],
                zorder=3 if top else 4)
    if study == "rvfail":
        ax.plot([], [], color="red", lw=1.2, ls=":", label="Migration round")
    if study == "rvfail":                          # logged rows / robots = round
        at = st.mean(json.load(open(glob.glob(os.path.join(
            RES, study, DIR.get(c, c), f"seed{s}", "*", "rvfail.json"))[0]))["task_logs_len"] / 20
            for c in conds for s in SEEDS)
        ax.axvline(at, color="black", lw=2, zorder=0, label="Lookup fails")
    ax.set(xlim=(0, 150), ylim=ylim, yticks=yticks,
           xlabel="Federated learning round", ylabel=ylabel)
    ax.legend(loc="upper left", ncol=ncol, **LEG)
    save(fig, name)


def fig_outcome(study, conds, name, ylabel="Migrations (%)"):
    """Stacked: exact state (solid), older copy (hatched), lost (white)."""
    fig, ax = new_ax()
    for i, c in enumerate(conds):
        ev = [events(study, c, s) for s in SEEDS]
        if study == "rvfail":                      # the migrations after the 2 hosts failed
            ev = [[r for r in e if r["rv_down"] == "1"] for e in ev]
        # 'older copy' = restored but not the exact learner state
        ex = [pct(e) for e in ev]
        old = [100.0 * sum(r["restored"] == "1" and r["state_exact"] != "1" for r in e) / len(e)
               for e in ev]
        a, b = st.mean(ex), st.mean(old)
        ax.bar(i, a, 0.72, color=COLOR[c], edgecolor="black", lw=1.2, zorder=2)
        ax.bar(i, b, 0.72, bottom=a, color="white", edgecolor=COLOR[c], hatch="//", lw=1.2, zorder=2)
        ax.bar(i, 100 - a - b, 0.72, bottom=a + b, color="white", edgecolor="black", lw=1.2, zorder=1)
        if ci(ex) > 0:
            ax.errorbar(i, a, yerr=[[min(ci(ex), a)], [min(ci(ex), 100 - a)]], color="black",
                        capsize=5, lw=1.8, zorder=5)
        ax.text(i, 103, f"{a:.1f}" if 99.5 <= a < 100 or 0 < a < 0.5 else f"{a:.0f}", ha="center", va="bottom", fontsize=20)
    ax.set(xlim=(-0.6, len(conds) - 0.4), ylim=(0, 142), yticks=[0, 25, 50, 75, 100],
           ylabel=ylabel)
    ax.set_xticks(range(len(conds)))
    ax.set_xticklabels([TICK[c] for c in conds], fontsize=17)
    ax.tick_params(axis="x", length=0)
    ax.legend(handles=[Patch(fc="#777777", ec="black", label="Exact state (value shown)"),
                       Patch(fc="white", ec="#777777", hatch="//", label="Older copy"),
                       Patch(fc="white", ec="black", label="Lost")],
              loc="upper center", ncol=3, **LEG)
    save(fig, name)


def fig_handoff(study, conds, name):
    """Median downtime without the restart of the program (container + Python +
    libraries), which is the same for every method."""
    def handoff(r):
        return (float(r["downtime_ms"]) - float(r["transfer_to_restore_ms"])
                + float(r["policy_load_ms"] or 0)) / 1000
    fig, ax = new_ax()
    for i, c in enumerate(conds):
        v = [st.median(handoff(r) for r in events(study, c, s)) for s in SEEDS]
        m = st.mean(v)
        ax.bar(i, m, 0.72, color=COLOR[c], edgecolor="black", lw=1.2)
        ax.errorbar(i, m, yerr=[[min(ci(v), m)], [ci(v)]], color="black", capsize=5, lw=1.8)
        ax.text(i, m + ci(v) + 0.08, f"{m:.1f}", ha="center", va="bottom", fontsize=20)
    ax.set(xlim=(-0.6, len(conds) - 0.4), ylim=(0, 4), yticks=[0, 1, 2, 3, 4],
           ylabel="Median handoff (s)")
    ax.set_xticks(range(len(conds)))
    ax.set_xticklabels([TICK[c] for c in conds], fontsize=17)
    ax.tick_params(axis="x", length=0)
    save(fig, name)


def fig_lost(study, conds, name):
    """Mean learner updates lost per migration: SAC train_step saved by the source
    minus the one the restarted robot begins with (0 after a cold start)."""
    fig, ax = new_ax()
    for i, c in enumerate(conds):
        v = [st.mean(float(r["train_step_pre"]) - float(r["train_step_post"])
                     for r in events(study, c, s)) / 1000 for s in SEEDS]
        m, e = st.mean(v), ci(v)
        ax.bar(i, m, 0.72, color=COLOR[c], edgecolor="black", lw=1.2)
        if e > 0:
            ax.errorbar(i, m, yerr=[[min(e, m)], [e]], color="black", capsize=5, lw=1.8)
        ax.text(i, m + e + 0.5, f"{m:.1f}" if m else "0", ha="center", va="bottom", fontsize=20)
    ax.set(xlim=(-0.6, len(conds) - 0.4), ylim=(0, 32), yticks=[0, 10, 20, 30],
           ylabel=r"Updates lost ($\times$10$^{3}$)")
    ax.set_xticks(range(len(conds)))
    ax.set_xticklabels([TICK[c] for c in conds], fontsize=17)
    ax.tick_params(axis="x", length=0)
    save(fig, name)


def extra_gb(cond, seed, study="random"):
    """Cumulative GB of state copies beyond the pull by the destination."""
    add = collections.Counter()
    if cond in ("store_rv", "dht_periodic"):
        for r in events(study, cond, seed):
            add[int(float(r["fl_round"]))] += (float(r["checkpoint_size_mb"] or 0)
                                               * int(r["replicas_placed"] or 0) / 1024)
    if cond == "dht_warm":                         # early copies + the final delta
        for r in events(study, cond, seed):
            add[int(float(r["fl_round"]))] += (float(r["early_mb"] or 0)
                                               + float(r["delta_mb"] or 0)) / 1024
    if cond == "app_warm":                         # pre-copies to the guessed node
        for r in events(study, cond, seed):
            add[int(float(r["fl_round"]))] += float(r["precopy_mb_sent"] or 0) / 1024
    if cond in ("periodic", "dht_periodic"):
        for r in rows(study, cond, seed, "periodic_copies.csv"):
            add[int(float(r["round"]))] += float(r["bytes_received"] or 0) / 2 ** 30
    return np.cumsum([add[x] for x in range(151)])


def fig_traffic(study="random", name="fig_random_copies"):
    fig, ax = new_ax()
    for i, c in enumerate(METHODS):
        v = [extra_gb(c, s, study)[-1] for s in SEEDS]
        m = st.mean(v)
        ax.bar(i, m, 0.72, color=COLOR[c], edgecolor="black", lw=1.2)
        ax.errorbar(i, m, yerr=ci(v), color="black", capsize=5, lw=1.8)
        ax.text(i, m + 0.6, f"{m:.1f}", ha="center", va="bottom", fontsize=20)
    ax.set(xlim=(-0.6, len(METHODS) - 0.4), ylim=(0, 24), yticks=[0, 5, 10, 15, 20],
           ylabel="Extra copies per run (GB)")
    ax.set_xticks(range(len(METHODS)))
    ax.set_xticklabels([TICK[c] for c in METHODS], fontsize=17)
    ax.tick_params(axis="x", length=0)
    save(fig, name)


def fig_tradeoff():
    fig, ax = new_ax()
    conds = METHODS
    for c in conds:
        x = st.mean(extra_gb(c, s)[-1] for s in SEEDS)
        v = [pct(events("random", c, s)) for s in SEEDS]
        ax.errorbar(x, st.mean(v), yerr=ci(v), color=COLOR[c], marker=MK[c], ms=13 if c == "dht_warm" else 17, capsize=5,
                    lw=1.8, mec="black", clip_on=False, zorder=6 if c == "dht_warm" else 3)
    ax.set(xlim=(-1, 21), ylim=(-6, 112), yticks=[0, 25, 50, 75, 100],
           xlabel="Extra copies per run (GB)", ylabel="Exact state kept (%)")
    for c in conds:
        ax.plot([], [], color=COLOR[c], marker=MK[c], ms=12, mec="black", ls="", label=LAB[c])
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.05), ncol=2, **LEG)
    save(fig, "fig_random_tradeoff")


def fig_hosts():
    """All three systems from the ONE job that ran the new record placement."""
    runs = []
    for p in sorted(glob.glob(os.path.join(RES, "store_fail", "*", "storefail.csv"))):
        with open(p, newline="") as f:
            rs = list(csv.DictReader(f))
        if any(r["system"] == "dht_warm" for r in rs):
            runs.append(rs)
    if len(runs) != 1:
        print(f"fig_host_failures skipped: {len(runs)} dht_warm store_fail runs (need 1)")
        return
    rs = runs[0]
    fig, ax = new_ax()
    for j, c in enumerate(["dht_warm", "store_rv", "central"]):
        for n in range(4):
            v = [r["fetched"] == "1" for r in rs if r["system"] == c and int(r["n_failed"]) == n]
            m, x = 100.0 * sum(v) / len(v), n + (j - 1) * 0.28
            ax.bar(x, m, 0.27, color=COLOR[c], edgecolor="black", lw=1.2,
                   label=LAB[c] if n == 0 else None)
            ax.text(x, m + 2, f"{m:g}", ha="center", va="bottom", fontsize=17)
    ax.set(xlim=(-0.55, 3.55), ylim=(0, 135), yticks=[0, 25, 50, 75, 100], xticks=range(4),
           xlabel="Failed hosts (of 5)", ylabel="Recovered (%)")
    ax.legend(loc="upper center", ncol=3, **LEG)
    save(fig, PARTIAL + "fig_host_failures")


def main():
    os.makedirs(os.path.join(OUT, PARTIAL), exist_ok=True)
    steps = r"Training steps ($\times$10$^{3}$)"
    ret = r"Eval return ($\times$10$^{3}$)"
    done = [x for x in ("random", "rvfail", "failpoint", "alive")
            if len(glob.glob(os.path.join(RES, x, "dht_warm", "seed*", "*", "task_logs.csv"))) == 3]
    print("studies with 3 dht_warm seeds:", done)
    for study in ("random", "rvfail", "failpoint"):
        if study not in done:
            continue
        fig_outcome(study, METHODS, f"fig_{study}_state",
                    "After failure (%)" if study == "rvfail" else "Migrations (%)")
        fig_curves(study, METHODS, "training_step", f"fig_{study}_steps", steps, (-4, 225),
                   [0, 50, 100, 150, 200])
        fig_curves(study, METHODS, "eval_return", f"fig_{study}_return", ret, (0, 5.6),
                   [0, 1, 2, 3, 4, 5])
    fig_handoff("random", METHODS, "fig_random_handoff")
    fig_lost("random", METHODS, "fig_random_lost")
    if "alive" in done:                            # not run for the other two methods
        fig_handoff("alive", [c for c in METHODS if c not in ("dht_periodic", "cold_restart")],
                    PARTIAL + "fig_alive_handoff")
    fig_tradeoff()
    fig_traffic()
    fig_hosts()


if __name__ == "__main__":
    main()
