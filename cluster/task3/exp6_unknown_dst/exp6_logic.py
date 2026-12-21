"""Exp6 destination plan, free of cluster I/O so it can be unit-tested
(test_exp6_logic.py).

Exp6 = Exp5 (the source crashes at a random moment after its save, same delay
in every condition) with the destination NOT known in advance. There are 3
robot nodes; at each migration the destination is drawn among the 2 nodes the
robot is not on, at migration time. Everything a condition can do ahead of the
migration therefore has to guess it:

  - App-CR warm pre-copies its bundle one round ahead to a guessed node (drawn
    independently of the real destination, so right half the time). A pre-copy
    on the wrong node is not used: the final copy is then a full copy from the
    source, as for App-CR cold, with no older copy to fall back on.
  - DHT-FRL needs no guess: it replicates at migration time to a node that is
    neither the source nor the destination (the coordinator, as in Exp5), and
    the destination finds the copy through the DHT.
  - App-CR cold / direct and cold restart never act ahead of the migration.

Draws depend only on (seed, robot, migration) and on where the robot is, which
follows the same draws, so every condition sees the same path and guesses.
"""
from __future__ import annotations

import random

from exp5_logic import Exp5EventWriter


def draw_node(kind: str, seed: int, cid: int, migration_index: int, src: str,
              client_nodes: list[str]) -> str:
    """One of the robot nodes other than `src`. `kind` keeps the destination
    draw ("dst") and warm's guess ("guess") independent of each other."""
    cands = sorted(n for n in client_nodes if n != src)
    return random.Random(f"exp6:{kind}:{seed}:{cid}:{migration_index}").choice(cands)


def plan(seed: int, cid: int, n_migrations: int, home: str,
         client_nodes: list[str]) -> list[dict]:
    """Each migration of robot `cid`: where it starts, the destination drawn at
    migration time, and App-CR warm's guess made one round earlier."""
    out, src = [], home
    for k in range(n_migrations):
        dst = draw_node("dst", seed, cid, k, src, client_nodes)
        guess = draw_node("guess", seed, cid, k, src, client_nodes)
        out.append({"src": src, "dst": dst, "guess": guess})
        src = dst
    return out


class Exp6EventWriter(Exp5EventWriter):
    """Exp5's columns + where App-CR warm guessed the destination would be."""
    FIELDNAMES = Exp5EventWriter.FIELDNAMES + [
        "dst_guess", "guess_right", "precopy_mb_sent"]
