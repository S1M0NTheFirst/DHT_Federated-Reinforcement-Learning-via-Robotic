#!/bin/bash
# Exp5 config — sourced by exp5_random_crash/run.sh AFTER
#   cluster/common/cluster_config.sh, task2/common/task2_config.sh (FL knobs,
#   pylibs2) and task3/common/task3_config.sh (task3 log/result roots).
# Exp5 = Exp1 with the source dying at a RANDOM moment. Same fleet, same
# migration schedule, same restore rules as Exp1, but instead of being killed
# at a protocol point (after save / mid-transfer / after transfer), every
# migration's source crashes a random delay after its bundle is saved, the same
# delay in every condition; whatever had not finished by then fails
# (exp5_logic.py). Exp5 reuses Exp1's worker, Flower server, DHT host and
# runner helpers unchanged, so the knobs those read keep their EXP1_ names.

# Condition (pass with msub -v EXP5_CONDITION=...):
#   dht_frl | app_cold | app_warm | tcp_scp | cold_restart   (as Exp1)
#   dht_r0       optional ablation (DHT record pointing at the source only)
#   a+b+...      a + list of the above, run one after another in one job
#   all          dht_frl, app_cold, app_warm, tcp_scp, cold_restart in one job
export EXP5_CONDITION="${EXP5_CONDITION:-dht_frl}"

# Ports: clear of task2 (redis 6579, flower 8570), Exp1 (redis 6779, flower 8870,
# DHT 23100.., ctrl 8790), Exp2 (redis 6679, DHT 23700.., ctrl 8690) and
# Exp3/Exp4 (DHT 23200.., ctrl 8900-8999). UDP between compute nodes is only
# open on 23000-24000 (admin rule, Sep 2026); TCP high ports are open.
export REDIS_PORT=6979
export FLOWER_PORT=9070
export EXP1_DHT_BASE_PORT=23050          # ring nodes use 23050..23050+n-1 per host (UDP)
export EXP1_CTRL_PORT=9090               # one control port per DHT host process (TCP)
export EXP1_DHT_NODES_PER_HOST=8         # 3 hosts -> 24-node Kademlia ring (as Exp1)
export EXP1_DHT_KSIZE=3
export EXP1_DHT_ALPHA=3
export EXP1_DHT_RPC_TIMEOUT=1.0

# DHT-FRL bundle replication, as Exp1: 1 replica on the third node.
export EXP1_REPLICAS=1
export EXP1_REPLICA_EXCLUDE_DST=1

# The random crash: each migration's source dies U(0, EXP5_CRASH_WINDOW) s after
# its bundle is saved. 5 s is about the median downtime of a fault-free
# application-level migration in the migration study (3.7-6.6 s, Fig. 3a), so
# the crash lands somewhere within a typical migration. Delays depend only on
# EXP5_SEED, the robot and the migration: identical in every condition.
export EXP5_CRASH_WINDOW=5.0
export EXP5_SEED=5

export EXP1_PROBE_TIMEOUT=300            # s to wait for a relaunched worker to report
export EXP1_MAX_LIFETIME=21600           # s; DHT hosts + workers self-exit after this
export EXP1_STALL_TIMEOUT=1800           # s without a new eval row -> FL stalled, stop
export EXP1_ROUND_TIMEOUT=150
export EXP1_SOURCE_GRACE=1200
export EXP1_WARMUP=1
export EXP1_PRECOPY_ROUNDS=1             # app_warm pre-copy, as Exp1
export EXP1_PRECOPY_WAIT=30
export EXP1_ROBOT_START_TIMEOUT=300
export EXP1_FLEET_START_TIMEOUT=600
export EXP1_FIRST_ROUND_TIMEOUT=600

# Same fleet and schedule as Exp1/task2 (each robot staggered by client_id % 5
# rounds). 20 robots x 5 migrations = 100 crashes per condition.
export TOTAL_FL_ROUNDS=150
export MIGRATION_ROUNDS="30,60,90,120,140"
export NUM_CLIENTS=20
export ROBOTS_PER_NODE=10

# Quick smoke run (~8-10 min per condition; all 5 ~1 h): -v OVR_EXP5_QUICK=1
if [[ -n "${OVR_EXP5_QUICK:-}" ]]; then
    export NUM_CLIENTS=4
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

# Scale test (~15-20 min per condition): FULL-size fleet (20 robots, 10 per
# client node) but a short run, to prove 40 crashes at full scale before
# spending ~1.6 h: -v OVR_EXP5_SCALE_TEST=1
if [[ -n "${OVR_EXP5_SCALE_TEST:-}" ]]; then
    export NUM_CLIENTS=20
    export ROBOTS_PER_NODE=10
    export TOTAL_FL_ROUNDS=12
    export MIGRATION_ROUNDS="4,8"
    export STEPS_PER_ROUND=300
    export MIN_BUFFER_FILL=300
    export EVAL_EPISODES=1
    export EXP1_PROBE_TIMEOUT=240
    export EXP1_MAX_LIFETIME=7200
    export EXP1_STALL_TIMEOUT=900
    export EXP1_ROUND_TIMEOUT=90
    export EXP1_SOURCE_GRACE=600
fi
