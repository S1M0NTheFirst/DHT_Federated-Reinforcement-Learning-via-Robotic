#!/bin/bash
# Exp3 config — sourced by exp3_overlay_scale/run.sh AFTER task3_config.sh.
# Exp3 = overlay cost vs number of clients: one Kademlia ring of N peers (one
# peer per robot/client) for each N, lookup + publish latency and hops per op.
# No robots, no FL, no Redis.

# UDP between compute nodes is only open on 23000-24000 (admin rule, Sep 2026).
# On each node, ring process p uses UDP ports
#   EXP3_DHT_BASE_PORT + p*EXP3_PEERS_PER_PROC + (0 .. EXP3_PEERS_PER_PROC-1)
# and TCP control port EXP3_CTRL_BASE_PORT + p.
export EXP3_DHT_BASE_PORT=23200       # exp1 uses 23100.., exp2 23700..
export EXP3_CTRL_BASE_PORT=8900       # exp1 8790, exp2 8690

# Peers per ring process, the same at every N: a bigger ring adds processes
# (spread over all nodes) instead of crowding one asyncio loop, so the client
# count is the only thing that changes between sizes.
export EXP3_PEERS_PER_PROC=8

export EXP3_SIZES="25 50 100 200 400 800"   # number of clients (ring members)
export EXP3_TRIALS=3                  # fresh ring per (trial, size); node IDs are random
export EXP3_KSIZE=3                   # same k as the paper's other overlay results
export EXP3_ALPHA=3                   # Kademlia lookup parallelism (library default)
export EXP3_RPC_TIMEOUT=1.0           # seconds before a silent peer counts as dead
export EXP3_KEYS=500                  # measured publishes, then lookups, per ring
export EXP3_REFRESH_WAVE=8            # ring processes refreshing routing tables at once
export EXP3_READY_TIMEOUT=600         # s for every peer of a ring to join
export EXP3_HOST_MAX_LIFETIME=1200    # ring processes self-exit after this (no orphans)
export EXP3_IDLE_S=30                 # s with no ops per ring, to measure a peer's idle cost

# Quick sanity run (~5 min):  ... run.sh -v OVR_EXP3_QUICK=1
if [[ -n "${OVR_EXP3_QUICK:-}" ]]; then
    export EXP3_SIZES="25 50"
    export EXP3_TRIALS=1
    export EXP3_KEYS=50
    export EXP3_IDLE_S=5
fi

# Rerun only some sizes / trials (msub -v splits on commas, so use ':'):
#   ... run.sh -v OVR_EXP3_SIZES=400:800,OVR_EXP3_TRIALS=1
[[ -n "${OVR_EXP3_SIZES:-}" ]] && export EXP3_SIZES="${OVR_EXP3_SIZES//:/ }"
[[ -n "${OVR_EXP3_TRIALS:-}" ]] && export EXP3_TRIALS="$OVR_EXP3_TRIALS"
# Other replication factor, e.g. -v OVR_EXP3_KSIZE=8 (separate job folder;
# the figure scripts pick the newest job per ksize).
[[ -n "${OVR_EXP3_KSIZE:-}" ]] && export EXP3_KSIZE="$OVR_EXP3_KSIZE"
true
