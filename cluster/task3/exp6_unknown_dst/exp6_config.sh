#!/bin/bash
# Exp6 config — sourced by exp6_unknown_dst/run.sh AFTER
#   cluster/common/cluster_config.sh, task2/common/task2_config.sh (FL knobs,
#   pylibs2) and task3/common/task3_config.sh (task3 log/result roots).
# Exp6 = Exp5 (random source crash, same delays as Exp5) on 4 nodes, with the
# destination drawn at migration time among the 2 robot nodes the robot is not
# on (exp6_logic.py). App-CR warm pre-copies to a guessed node one round ahead.
# Exp6 reuses Exp1's worker, Flower server, DHT host and runner helpers and
# Exp5's migration logic unchanged, so the knobs those read keep their names.

# Condition (pass with msub -v EXP6_CONDITION=...):
#   dht_frl | app_cold | app_warm | tcp_scp | cold_restart   (as Exp5)
#   a+b+...      a + list of the above, run one after another in one job
#   all          dht_frl, app_cold, app_warm, tcp_scp, cold_restart in one job
export EXP6_CONDITION="${EXP6_CONDITION:-dht_frl}"

# Ports: clear of task2 (redis 6579, flower 8570), Exp1 (6779, 8870, DHT
# 23100.., ctrl 8790), Exp2 (6679, DHT 23700.., ctrl 8690), Exp3/Exp4 (DHT
# 23200.., ctrl 8900-8999) and Exp5 (6979, 9070, DHT 23050..23057, ctrl 9090).
# UDP between compute nodes is only open on 23000-24000 (admin rule, Sep 2026).
export REDIS_PORT=7079
export FLOWER_PORT=9170
export EXP1_DHT_BASE_PORT=23060          # ring nodes use 23060..23060+n-1 per host (UDP)
export EXP1_CTRL_PORT=9190               # one control port per DHT host process (TCP)
export EXP1_DHT_NODES_PER_HOST=6         # 4 hosts -> 24-node Kademlia ring (as Exp5)
export EXP1_DHT_KSIZE=3
export EXP1_DHT_ALPHA=3
export EXP1_DHT_RPC_TIMEOUT=1.0

# DHT-FRL bundle replication, as Exp5: 1 replica on a node that is neither the
# source nor the destination (the coordinator comes first).
export EXP1_REPLICAS=1
export EXP1_REPLICA_EXCLUDE_DST=1

# The random crash, as Exp5: the source dies U(0, window) s after its save.
# EXP6_CRASH_SEED=5 gives every (robot, migration) Exp5's delay.
export EXP6_CRASH_WINDOW=5.0
export EXP6_CRASH_SEED=5
# Destinations (drawn at migration time) and App-CR warm's guesses.
export EXP6_SEED=6

export EXP1_PROBE_TIMEOUT=300            # s to wait for a relaunched worker to report
export EXP1_MAX_LIFETIME=21600           # s; DHT hosts + workers self-exit after this
export EXP1_STALL_TIMEOUT=1800           # s without a new eval row -> FL stalled, stop
export EXP1_ROUND_TIMEOUT=150
export EXP1_SOURCE_GRACE=1200
export EXP1_WARMUP=1
export EXP1_PRECOPY_ROUNDS=1             # app_warm pre-copy, as Exp5
export EXP1_PRECOPY_WAIT=30
export EXP1_ROBOT_START_TIMEOUT=300
export EXP1_FLEET_START_TIMEOUT=600
export EXP1_FIRST_ROUND_TIMEOUT=600

# Same fleet and schedule as Exp5, spread over 3 robot nodes (7/7/6 robots).
export TOTAL_FL_ROUNDS=150
export MIGRATION_ROUNDS="30,60,90,120,140"
export NUM_CLIENTS=20
export ROBOTS_PER_NODE=7

# Quick smoke run (~10 min per condition): -v OVR_EXP6_QUICK=1
if [[ -n "${OVR_EXP6_QUICK:-}" ]]; then
    export NUM_CLIENTS=6
    export ROBOTS_PER_NODE=2
    export TOTAL_FL_ROUNDS=12
    export MIGRATION_ROUNDS="4,8"
    export STEPS_PER_ROUND=300
    export MIN_BUFFER_FILL=300
    export EVAL_EPISODES=1
    export EXP1_PROBE_TIMEOUT=240
    export EXP1_MAX_LIFETIME=7200
    export EXP1_STALL_TIMEOUT=900
    export EXP1_ROUND_TIMEOUT=60
    export EXP1_SOURCE_GRACE=600
fi
