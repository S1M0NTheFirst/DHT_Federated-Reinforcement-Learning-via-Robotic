"""
Exp1 figures (same look as make_exp2_figures.py / task2 figures), PDF only.
State after a source failure:
  exp1_state_preserved  : % of failures whose robot resumed with its full state,
                          per kill point and condition (App-CR warm's restores
                          of an older pre-copy stacked on top, hatched)
Effect on learning (median over the 20 robots, IQR band, waves dotted red):
  exp1_eval_return      : eval return vs FL round
  exp1_experience       : env steps of training history each robot still has
  exp1_episode_length   : eval episode length (steps before the Hopper falls)
  exp1_entropy          : SAC policy entropy (log): a lost state resets it
  exp1_recovery         : eval return after a wave, % of its pre-wave level
  exp1_experience_return: exp1_experience above exp1_eval_return (2 panels)
Reads the newest full job of each condition under
task3/results/exp1_source_failure/<condition>/<jobid>/. A run stopped early
(e.g. cold_restart) is drawn up to the round it reached.
Usage: python3 make_exp1_figures.py [--results DIR] [--figdir DIR]
"""
import argparse
import csv
import glob
import json
import os
import statistics as st

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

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
DEFAULT_RES = os.path.join(HERE, "..", "results", "exp1_source_failure")
DEFAULT_FIG = os.path.join(HERE, "figures")

# task2 colours for the shared conditions; the DHT ablation gets a light blue.
ORDER = ["dht_frl", "dht_r0", "app_cold", "app_warm", "tcp_scp", "cold_restart"]
# Same colours / names as the task2 paper figures (make_task2_figures.py).
COLOR = {"dht_frl": "#0072B2", "dht_r0": "#56B4E9", "app_cold": "#009E73",
         "app_warm": "#9467BD", "tcp_scp": "#E69F00", "cold_restart": "#D55E00"}
HATCH = {"dht_frl": "", "dht_r0": "//", "app_cold": "", "app_warm": "",
         "tcp_scp": "", "cold_restart": "\\\\"}
LS = {"dht_frl": "-", "dht_r0": (0, (5, 1)), "app_cold": "-.",
      "app_warm": (0, (1, 1)), "tcp_scp": "--", "cold_restart": (0, (3, 1, 1, 1))}
LAB = {"dht_frl": "DHT-FRL", "dht_r0": "DHT, no replica", "app_cold": "App-CR cold",
       "app_warm": "App-CR warm", "tcp_scp": "App-CR direct (scp)",
       "cold_restart": "Cold restart"}
KP = ["after_save", "mid_transfer", "after_transfer"]
KP_LAB = {"after_save": "After save", "mid_transfer": "Mid-transfer",
          "after_transfer": "After transfer"}
LEG = dict(fontsize=15, handlelength=1.8, handletextpad=0.5, labelspacing=0.28,
           borderpad=0.3, frameon=False)


def newest_runs(res_root):
    runs = {}
    for cond in ORDER:
        cands = [os.path.dirname(p) for p in
                 glob.glob(os.path.join(res_root, cond, "*", "migration_events.csv"))]
        full = [d for d in cands if int(meta(d).get("num_clients") or 0) >= 20
                and int(meta(d).get("rounds") or 0) >= 150]
        if full or cands:
            runs[cond] = max(full or cands, key=os.path.getmtime)
    return runs


def all_events(run):
    return list(csv.DictReader(open(os.path.join(run, "migration_events.csv"))))


def real_kill(r):
    # kill_ok=0: the runner could not confirm it killed the source (e.g. it had
    # already exited by itself) -> not a real source failure. Older CSVs
    # without the column count as confirmed.
    return str(r.get("kill_ok", "1")).strip() not in ("0", "0.0")


def events(run):
    """Events used in every figure and statistic: confirmed source kills only."""
    return [r for r in all_events(run) if real_kill(r)]


def num(r, k, default=np.nan):
    try:
        return float(r[k])
    except (KeyError, TypeError, ValueError):
        return default


def curve(run):
    # task_logs.csv is written by Flower when FL finishes; a run cut short
    # (stall / walltime) only has the runner's periodic snapshot.
    p = os.path.join(run, "task_logs.csv")
    if not os.path.exists(p):
        p = os.path.join(run, "task_logs.partial.csv")
    if not os.path.exists(p):
        return [], []
    d = {}
    for r in csv.DictReader(open(p)):
        try:
            rd, ev = int(float(r["fl_round"])), float(r["eval_return"])
        except (KeyError, ValueError):
            continue
        d.setdefault(rd, []).append(ev)
    xs = sorted(d)
    return xs, [st.mean(d[x]) for x in xs]


def meta(run):
    p = os.path.join(run, "exp1_meta.json")
    return json.load(open(p)) if os.path.exists(p) else {}


def frame(ax):
    ax.tick_params(direction="in", which="both", top=True, right=True)


def save(fig, figdir, name):
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.2196, top=0.914)
    fig.savefig(os.path.join(figdir, f"{name}.pdf"))
    plt.close(fig)
    print("wrote", name + ".pdf")


def preserved_pct(rows):
    if not rows:
        return np.nan
    return 100.0 * sum(num(r, "restored", 0) == 1 for r in rows) / len(rows)


def grouped_bars(ax, runs, value_fn, fmt, top):
    conds = [c for c in ORDER if c in runs]
    w = 0.8 / max(1, len(conds))
    for i, c in enumerate(conds):
        rows = events(runs[c])
        vals = [value_fn([r for r in rows if r.get("kill_point") == kp]) for kp in KP]
        xs = np.arange(len(KP)) + (i - (len(conds) - 1) / 2) * w
        bars = ax.bar(xs, [0 if np.isnan(v) else v for v in vals], w,
                      color=COLOR[c], hatch=HATCH[c], edgecolor="black",
                      linewidth=0.8, label=LAB[c], zorder=2)
        for b, v in zip(bars, vals):
            if not np.isnan(v):
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + top * 0.02,
                        fmt(v), ha="center", va="bottom", fontsize=13)
    ax.set_xticks(range(len(KP)))
    ax.set_xticklabels([KP_LAB[k] for k in KP])
    ax.set_xlabel("When the source was killed")
    frame(ax)


def is_stale(r):
    return num(r, "restored_stale", 0) == 1


def fig_state(runs, figdir):
    """Fresh restores solid; stale (older pre-copy) restores stacked on top,
    lighter and hatched, so they are never mistaken for a full recovery."""
    from matplotlib.patches import Patch
    conds = [c for c in ORDER if c in runs]
    w = 0.8 / max(1, len(conds))
    fig, ax = plt.subplots(figsize=(9.4, 4.2))
    any_stale = False
    for i, c in enumerate(conds):
        rows = events(runs[c])
        xs = np.arange(len(KP)) + (i - (len(conds) - 1) / 2) * w
        fresh, stale = [], []
        for kp in KP:
            sel = [r for r in rows if r.get("kill_point") == kp]
            n = len(sel) or np.nan
            fresh.append(100.0 * sum(num(r, "restored", 0) == 1 and not is_stale(r)
                                     for r in sel) / n)
            stale.append(100.0 * sum(is_stale(r) for r in sel) / n)
        f0 = [0 if np.isnan(v) else v for v in fresh]
        s0 = [0 if np.isnan(v) else v for v in stale]
        ax.bar(xs, f0, w, color=COLOR[c], hatch=HATCH[c], edgecolor="black",
               linewidth=0.8, label=LAB[c], zorder=2)
        if any(s0):
            any_stale = True
            ax.bar(xs, s0, w, bottom=f0, color=COLOR[c], alpha=0.45, hatch="xx",
                   edgecolor="black", linewidth=0.8, zorder=2)
        for x, fv, sv in zip(xs, fresh, stale):
            if np.isnan(fv):
                continue
            txt = f"{fv:.0f}" if not sv else f"{fv:.0f}+{sv:.0f}"
            ax.text(x, (fv + sv) + 2, txt, ha="center", va="bottom",
                    fontsize=10 if len(conds) > 4 else 13)
    ax.set_xticks(range(len(KP)))
    ax.set_xticklabels([KP_LAB[k] for k in KP])
    ax.set_xlabel("When the source was killed")
    frame(ax)
    ax.set_ylabel("State preserved (%)")
    handles, labels = ax.get_legend_handles_labels()
    if any_stale:
        handles.append(Patch(facecolor="white", hatch="xx", edgecolor="black",
                             label="stale pre-copy"))
        labels.append("stale pre-copy")
    ax.set_ylim(0, 165)          # headroom for a 3-row legend above the bars
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.legend(handles, labels, loc="upper center", ncol=3, **LEG)
    save(fig, figdir, "exp1_state_preserved")


def task_rows(run):
    """Per-robot, per-round rows (task_logs.csv; the periodic snapshot for a run
    that stopped early)."""
    for name in ("task_logs.csv", "task_logs.partial.csv"):
        p = os.path.join(run, name)
        if os.path.exists(p):
            return list(csv.DictReader(open(p)))
    return []


def per_round(run, field):
    """{round: [value of `field` for each robot]}"""
    d = {}
    for r in task_rows(run):
        try:
            d.setdefault(int(float(r["fl_round"])), []).append(float(r[field]))
        except (KeyError, ValueError):
            pass
    return d


def waves_of(runs):
    w = set()
    for run in runs.values():
        w |= {int(x) for x in str(meta(run).get("migration_rounds") or "").split(",")
              if x.strip()}
    return sorted(w)


def mark_waves(ax, runs):
    for w in waves_of(runs):
        ax.axvline(w, color="red", ls=":", lw=1.4, zorder=1)


def band(ax, c, series, scale=1.0, label=True):
    """Median over robots with an IQR band."""
    xs = sorted(series)
    if not xs:
        return
    q = np.array([np.percentile(series[x], (25, 50, 75)) for x in xs]) * scale
    ax.plot(xs, q[:, 1], color=COLOR[c], ls=LS[c], lw=2.4,
            label=LAB[c] if label else None, zorder=3)
    ax.fill_between(xs, q[:, 0], q[:, 2], color=COLOR[c], alpha=0.15, lw=0, zorder=2)


def line_fig(runs, figdir, name, field, ylabel, scale=1.0, log=False,
             legend="upper left", ylim=None, ncol=2):
    fig, ax = plt.subplots(figsize=(9.4, 4.2))
    for c in ORDER:
        if c in runs:
            band(ax, c, per_round(runs[c], field), scale)
    mark_waves(ax, runs)
    if log:
        ax.set_yscale("log")
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_xlabel("FL round")
    ax.set_ylabel(ylabel)
    frame(ax)
    ax.legend(loc=legend, ncol=ncol, **LEG)
    save(fig, figdir, name)


def fig_learning(runs, figdir):
    line_fig(runs, figdir, "exp1_eval_return", "eval_return", "Eval return")
    line_fig(runs, figdir, "exp1_experience", "training_step",
             "Robot experience\n(k env steps)", scale=1e-3)
    line_fig(runs, figdir, "exp1_episode_length", "eval_episode_len",
             "Eval episode length\n(steps)")
    line_fig(runs, figdir, "exp1_entropy", "policy_entropy", "Policy entropy",
             log=True, legend="upper center", ylim=(0.03, 8), ncol=3)


def fig_recovery(runs, figdir, before=3, after=20):
    """Fleet eval return aligned at each wave start, as % of the `before` rounds
    before it; mean over the waves with `after` rounds of data after them."""
    fig, ax = plt.subplots(figsize=(9.4, 4.2))
    ks = list(range(-before, after + 1))
    for c in ORDER:
        if c not in runs:
            continue
        med = {x: float(np.median(v)) for x, v in per_round(runs[c], "eval_return").items()}
        rows = []
        for w in waves_of({c: runs[c]}):
            if all(w + k in med for k in ks):
                pre = np.mean([med[w - d] for d in range(1, before + 1)])
                rows.append([100.0 * med[w + k] / pre for k in ks])
        if rows:
            ax.plot(ks, np.mean(rows, axis=0), color=COLOR[c], ls=LS[c], lw=2.6,
                    label=LAB[c], zorder=3)
    ax.axvline(0, color="red", ls=":", lw=1.4, zorder=1)
    ax.set_xlabel("Rounds since the migration wave began")
    ax.set_ylabel("Eval return\n(% of pre-wave)")
    frame(ax)
    ax.legend(loc="upper left", ncol=2, **LEG)
    ax.margins(y=0.15)
    save(fig, figdir, "exp1_recovery")


def fig_experience_return(runs, figdir):
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9.4, 6.6), sharex=True)
    for c in ORDER:
        if c in runs:
            band(a1, c, per_round(runs[c], "training_step"), 1e-3)
            band(a2, c, per_round(runs[c], "eval_return"), label=False)
    for a in (a1, a2):
        mark_waves(a, {c: r for c, r in runs.items()})
        frame(a)
    a1.set_ylabel("Experience\n(k steps)")
    a2.set_ylabel("Eval return")
    a2.set_xlabel("FL round")
    a1.legend(loc="upper left", ncol=2, **LEG)
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "exp1_experience_return.pdf"))
    plt.close(fig)
    print("wrote exp1_experience_return.pdf")


def wave_dips(run):
    """Per migration wave: fleet eval return in the 3 rounds before the wave vs
    the lowest mean in the 10 rounds from the wave on (the stagger spans 5)."""
    xs, ys = curve(run)
    d = dict(zip(xs, ys))
    out = []
    for w in (int(x) for x in str(meta(run).get("migration_rounds") or "").split(",")
              if x.strip()):
        pre = [d[r] for r in range(w - 3, w) if r in d]
        post = [d[r] for r in range(w, w + 10) if r in d]
        if pre and post and st.mean(pre) > 0:
            out.append((w, 100.0 * (min(post) - st.mean(pre)) / st.mean(pre)))
    return out


def print_summary(runs):
    for c in ORDER:
        if c not in runs:
            continue
        rows = events(runs[c])
        bad = [r for r in all_events(runs[c]) if not real_kill(r)]
        m = meta(runs[c])
        print(f"\n=== {LAB[c]} ({c}): {len(rows)} migrations, run {os.path.basename(runs[c])}"
              f", replicas={m.get('replicas')}")
        if bad:
            print(f"  EXCLUDED {len(bad)} event(s) with kill_ok=0 (source kill not "
                  f"confirmed): " + ", ".join(
                      f"{r.get('robot_id')} round {r.get('fl_round')} ({r.get('kill_point')})"
                      for r in bad))
        for kp in KP:
            sel = [r for r in rows if r.get("kill_point") == kp]
            if not sel:
                continue
            back = [r for r in sel if num(r, "robot_back", 0) == 1]
            dt = [num(r, "downtime_ms") / 1000 for r in back]
            rep = [num(r, "replay_buffer_entries_restored", 0) for r in sel
                   if num(r, "restored", 0) == 1]
            served = {}
            for r in sel:
                served[r.get("served_by", "")] = served.get(r.get("served_by", ""), 0) + 1
            st_rows = [r for r in sel if is_stale(r)]
            stale_txt = ""
            if st_rows:
                ages = [num(r, "stale_rounds") for r in st_rows]
                ents = [num(r, "stale_replay_entries") for r in st_rows]
                ages = [a for a in ages if not np.isnan(a)]
                ents = [e for e in ents if not np.isnan(e)]
                stale_txt = (f" (of which STALE pre-copy {len(st_rows)}: "
                             f"~{st.median(ages) if ages else float('nan'):.0f} round(s), "
                             f"~{st.median(ents) if ents else float('nan'):.0f} replay "
                             f"entries old)")
            print(f"  {kp:14s} n={len(sel):3d} state preserved {preserved_pct(sel):5.1f}%{stale_txt} "
                  f"| robot back {100 * len(back) / len(sel):5.1f}% "
                  f"| median downtime {st.median(dt) if dt else float('nan'):6.1f}s "
                  f"| replay restored ~{st.median(rep) if rep else 0:.0f} "
                  f"| served_by {served}")
        if c.startswith("dht"):
            for k in ("replicate_ms", "dht_put_ms", "dht_get_ms"):
                v = [num(r, k) for r in rows if not np.isnan(num(r, k))]
                if v:
                    print(f"  median {k}: {st.median(v):.1f}")
        dips = wave_dips(runs[c])
        if dips:
            print("  fleet eval-return change after each wave: " +
                  ", ".join(f"round {w}: {p:+.1f}%" for w, p in dips))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=DEFAULT_RES,
                    help="exp1_source_failure results root (newest job per condition)")
    ap.add_argument("--figdir", default=DEFAULT_FIG)
    a = ap.parse_args()
    runs = newest_runs(a.results)
    if not runs:
        raise SystemExit(f"no migration_events.csv under {a.results}/<condition>/<jobid>/")
    os.makedirs(a.figdir, exist_ok=True)
    for c, run in runs.items():
        print(f"{c}: {run}")
    fig_state(runs, a.figdir)
    fig_learning(runs, a.figdir)
    fig_recovery(runs, a.figdir)
    fig_experience_return(runs, a.figdir)
    print_summary(runs)
    print("\n->", a.figdir)


if __name__ == "__main__":
    main()
