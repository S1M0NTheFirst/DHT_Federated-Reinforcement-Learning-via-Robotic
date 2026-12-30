"""Training steps held by each of the 20 robots, round by round, in the "before" test (precrash,
seed 0, one run per method) -> figures/two_copies/fig_every_robot.pdf. White = no log row.

    python evaluation/make_every_robot.py
"""
import os

import matplotlib.pyplot as plt
import numpy as np

import make_task4_figures as M

NAME = {"dht_warm": "DHT-FRL", "store_rv": "Store-RV", "periodic": "Periodic",
        "dht_periodic": "DHT+Periodic", "tcp_scp": "CR direct", "app_cold": "CR cold",
        "app_warm": "CR warm", "cold_restart": "Cold restart"}


def robots():
    fig, ax = plt.subplots(1, 8, figsize=(7.16, 1.45), sharey=True)
    fig.subplots_adjust(left=0.055, right=0.905, top=0.86, bottom=0.27, wspace=0.1)
    for a, c in zip(ax, M.METHODS):
        z = np.full((20, 151), np.nan)
        for r in M.rows("precrash", c, 0, "task_logs.csv"):
            z[int(r["robot_id"][-3:]), int(float(r["fl_round"]))] = float(r["training_step"]) / 1000
        im = a.imshow(z[:, 1:], cmap="viridis", vmin=0, vmax=150, aspect="auto",
                      extent=(0.5, 150.5, 20.5, 0.5), interpolation="nearest")
        a.set_title(NAME[c], fontsize=7.5, fontweight="bold" if c == "dht_warm" else "normal", pad=3)
        a.set(xticks=[50, 100], yticks=[1, 10, 20])
        a.set_facecolor("white")
        print(c, "missing cells", int(np.isnan(z[:, 1:]).sum()), "mean end", np.nanmean(z[:, -1]))
    ax[0].set_ylabel("Robot")
    fig.text(0.48, 0.05, "Federated learning round", ha="center", va="bottom", fontsize=8)
    cb = fig.colorbar(im, cax=fig.add_axes([0.918, 0.27, 0.012, 0.59]), ticks=[0, 50, 100, 150])
    cb.set_label(r"Steps held ($\times$10$^{3}$)", labelpad=2)
    M.save(fig, "fig_every_robot")


RC = {"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
      "axes.linewidth": 0.7, "xtick.direction": "in", "ytick.direction": "in",
      "xtick.major.width": 0.7, "ytick.major.width": 0.7, "xtick.major.size": 2.5,
      "ytick.major.size": 2.5}

if __name__ == "__main__":
    M.DIR = {"dht_warm": "dht_warm2"}
    M.OUT = os.path.join(M.OUT, "two_copies")
    plt.rcParams.update(RC)
    robots()
