#!/bin/bash
# task4 config — sourced by task4/run.sh AFTER cluster/common/cluster_config.sh
# and task2/common/task2_config.sh (FL knobs, pylibs2). task4 = the ICDCS
# re-run campaign on the new testbed. task2/task3 code and results untouched.
#
# Pass knobs with msub -v (comma-separated; use + inside a value for lists):
#   T4_STUDY      random | failpoint | alive | p1
#   T4_CONDITION  one condition, a + list, or all (= every condition of the study)
#   T4_SEED       0 | 1 | 2   (seed 0 reproduces task3's crash delays / paths)

export TASK4_ROOT="${CLUSTER_ROOT}/task4"
export LOG_ROOT="${TASK4_ROOT}/logs"
export RESULTS_ROOT="${TASK4_ROOT}/results"

export T4_STUDY="${T4_STUDY:-random}"
export T4_CONDITION="${T4_CONDITION:-dht_frl}"
export T4_SEED="${T4_SEED:-0}"

# ---- Testbed: 1 coordinator + T4_N_WORKERS workers, 20 robots ---------------
export T4_N_WORKERS="${T4_N_WORKERS:-4}"
export NUM_CLIENTS=20
export ROBOTS_PER_NODE=$(( (NUM_CLIENTS + T4_N_WORKERS - 1) / T4_N_WORKERS ))
export T4_REPLICAS="${T4_REPLICAS:-2}"     # bundle copies on workers (never src/dst/coordinator)

# ---- Ports (clear of task2 6579/8570, task3 6679-7079 / 8690-9190 / UDP 23050-23757)
# UDP between compute nodes is only open on 23000-24000 (admin rule, Sep 2026).
export REDIS_PORT=7279                     # controller Redis on the coordinator
export FLOWER_PORT=9370
export EXP1_DHT_BASE_PORT=23300            # ring peers on each WORKER use 23300..+n-1 (UDP)
export EXP1_CTRL_PORT=9390                 # one control port per DHT host process (TCP)
export EXP1_DHT_NODES_PER_HOST=6           # 4 workers -> 24-peer ring (as task3)
export EXP1_DHT_KSIZE=3
export EXP1_DHT_ALPHA=3
export EXP1_DHT_RPC_TIMEOUT=1.0

# ---- Store-RV: records in a replicated store on workers (same r, same protocol)
export T4_STORE_BACKEND="${T4_STORE_BACKEND:-etcd}"      # etcd | redis
export T4_ETCD_BIN="${T4_ETCD_BIN:-$HOME/opt/etcd/etcd}"  # static binary, no root needed
export T4_ETCD_MEMBERS=3                   # on the first 3 workers
export T4_ETCD_CLIENT_PORT=9480
export T4_ETCD_PEER_PORT=9481
export T4_STORE_REDIS_PORT=7280            # redis backend: primary on worker 1, replica on worker 2

# ---- Periodic copies and the P1 study ---------------------------------------
export T4_PERIODIC_EVERY="${T4_PERIODIC_EVERY:-1}"   # rounds between periodic copies
export T4_ZOMBIE_ROUNDS="${T4_ZOMBIE_ROUNDS:-3}"     # p1: rounds the old source keeps training

# ---- Crash model (as task3 Exp5/Exp6) ---------------------------------------
export T4_CRASH_WINDOW=5.0
# precrash: U(0, this) s from the start of the last round before a planned
# migration (a normal round takes ~18 s; early copies are ready after ~13.5 s)
export T4_PRECRASH_WINDOW="${T4_PRECRASH_WINDOW:-18.0}"

# ---- Exp1 machinery timeouts (read by task3's runner helpers) ----------------
export EXP1_PROBE_TIMEOUT=300
export EXP1_MAX_LIFETIME=21600
export EXP1_STALL_TIMEOUT=1800
export EXP1_ROUND_TIMEOUT=150
export EXP1_SOURCE_GRACE=1200
export EXP1_WARMUP=1
export EXP1_PRECOPY_ROUNDS=1
export EXP1_PRECOPY_WAIT=30
export EXP1_ROBOT_START_TIMEOUT=300
export EXP1_FLEET_START_TIMEOUT=600
export EXP1_FIRST_ROUND_TIMEOUT=600

# Same schedule as task2/task3: 20 robots x 5 migrations = 100 events per run.
export TOTAL_FL_ROUNDS=150
export MIGRATION_ROUNDS="30,60,90,120,140"

# Quick smoke run (~10 min per condition): -v ...,OVR_T4_QUICK=1
if [[ -n "${OVR_T4_QUICK:-}" ]]; then
    export NUM_CLIENTS=$(( 2 * T4_N_WORKERS ))
    export ROBOTS_PER_NODE=2
    export TOTAL_FL_ROUNDS=12
    export MIGRATION_ROUNDS="4,8"
    export T4_RVFAIL_AFTER="${T4_RVFAIL_AFTER:-4}"   # rvfail smoke: fail mid-wave 1
    export T4_RVFAIL_QUIET_S="${T4_RVFAIL_QUIET_S:-5}"
    export T4_PRECRASH_WINDOW="${OVR_T4_PRECRASH_WINDOW:-6.0}"
    export STEPS_PER_ROUND=300
    export MIN_BUFFER_FILL=300
    export EVAL_EPISODES=1
    export EXP1_PROBE_TIMEOUT=240
    export EXP1_MAX_LIFETIME=7200
    export EXP1_STALL_TIMEOUT=900
    export EXP1_ROUND_TIMEOUT=60
    export EXP1_SOURCE_GRACE=600
fi

# Scale test (~15-20 min per condition): full 20-robot fleet, short run.
if [[ -n "${OVR_T4_SCALE_TEST:-}" ]]; then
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
