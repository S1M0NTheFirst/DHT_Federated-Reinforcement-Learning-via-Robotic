"""Figures of the ICDCS evaluation -> <paper folder>/new_testbed/, named by their number in the paper.
Final design (2 early copies); every method comparison shows all 8 methods.

  fig1   motivation: return with a direct copy, source alive or crashed (alive / precrash, tcp_scp)
  fig3a  state kept, crash before               fig4a  return, crash before
  fig3b  state kept, crash during               fig4b  training steps, rendezvous failure
  fig3c  state kept, during + rendezvous        fig4c  bundles recovered after host failures
         failure                                fig5   training steps of every robot (seed 0)
  fig3d  data copied, crash before / during     fig6   overlay scaling (copy of new_fig/fig5b.pdf,
                                                       older testbed, not redrawn here)

fig4c tests record and bundle placement alone; early copies play no part in it.
Figures the paper does not use are in new_testbed/unused/.

    python evaluation/make_paper_figures.py
"""
import os
import shutil

import matplotlib.pyplot as plt

import make_before_after_figures as B
import make_every_robot as R
import make_task4_figures as M

PAPER = os.path.join(M.HERE, "..", "..", "..", "IPDPS_Oct_2026_Light_migration_Robots")
M.OUT, M.PARTIAL = os.path.join(PAPER, "new_testbed"), ""


def rename(old, new):
    os.replace(os.path.join(M.OUT, old + ".pdf"), os.path.join(M.OUT, new + ".pdf"))


def motivation():
    """Same method and schedule; the source stays alive or crashes in the last round before the move."""
    rc = {"font.size": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
          "axes.linewidth": 0.6, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
          "xtick.major.size": 2.5, "ytick.major.size": 2.5}
    with plt.rc_context(rc):
        fig, ax = plt.subplots(figsize=(3.45, 1.65))
        fig.subplots_adjust(left=0.095, right=0.695, bottom=0.2, top=0.975)
        for x in (30, 60, 90, 120, 140):
            ax.axvline(x, color="#888888", lw=0.6, ls=":", zorder=0)
        for study, col, y, lab in (("alive", "#0072B2", 2.95, "Source stays alive"),
                                   ("precrash", "#D55E00", 0.45, "Source crashes just\nbefore migration")):
            x, m, lo, hi = M.curve(study, "tcp_scp", "eval_return")
            kept = sum(M.pct(M.events(study, "tcp_scp", s)) for s in M.SEEDS) / len(M.SEEDS)
            print(study, "kept", round(kept, 1), "return, last 10 rounds", round(1000 * m[-10:].mean()))
            ax.fill_between(x, lo, hi, color=col, alpha=0.13, lw=0)
            ax.plot(x, m, color=col, lw=1.5)
            ax.text(155, y, f"{lab}\n({kept:.0f}% of states kept)", fontsize=6.8, va="center",
                    linespacing=1.05)
            ax.plot([150, 153.5], [m[-1], y], color=col, lw=0.8, clip_on=False)
        ax.plot([], [], color="#888888", lw=0.6, ls=":", label="Fleet starts to migrate")
        ax.legend(loc="upper left", **M.LEG, fontsize=6.8)
        ax.set(xlim=(0, 150), ylim=(0, 3.6), yticks=[0, 1, 2, 3], xticks=[0, 30, 60, 90, 120, 150],
               xlabel="Federated learning round", ylabel=r"Fleet return ($\times$10$^3$)")
        ax.yaxis.labelpad, ax.xaxis.labelpad = 2, 1.5
        ax.tick_params(direction="in", top=True, right=True, pad=2)
        M.save(fig, "fig1")


motivation()
B.setup()
B.MARK = False                # the captions name the methods with one seed
B.kept_panel("precrash", "fig3a")
B.kept_panel("random", "fig3b")
B.kept_panel("rvfail", "fig3c")
B.copies_panel("fig3d")
B.fig_curves("precrash", "fig4a", "eval_return", r"Eval return ($\times$10$^{3}$)",
             5.6, [0, 1, 2, 3, 4, 5])
B.fig_curves("rvfail", "fig4b", "training_step", r"Training steps ($\times$10$^{3}$)",
             230, [0, 50, 100, 150, 200])
M.fig_hosts()
rename("fig_host_failures", "fig4c")
plt.rcParams.update(R.RC)
R.robots()
rename("fig_every_robot", "fig5")
shutil.copyfile(os.path.join(PAPER, "new_fig", "fig5b.pdf"), os.path.join(M.OUT, "fig6.pdf"))
