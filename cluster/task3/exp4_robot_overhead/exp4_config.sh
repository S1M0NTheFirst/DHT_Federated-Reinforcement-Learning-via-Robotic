#!/bin/bash
# Exp4 config — sourced by exp4_robot_overhead/run.sh AFTER task3_config.sh.
# Exp4 = runtime overhead of the overlay on a robot: the task2 SAC learner
# (online_sac_worker.OnlineSACRobot, unchanged, in robot.sif) and one DHT peer
# share the same pinned cores on the robot node, while a ring of EXP4_RING
# peers runs on the other nodes. Training throughput is timed per window with
# the peer suspended / idle / under DHT load.

# Ring on the two other nodes (UDP 23000-24000 only between nodes).
export EXP4_RING=800                  # ring peers besides the robot's own peer
export EXP4_PEERS_PER_PROC=8          # as in exp3
export EXP4_DHT_BASE_PORT=23200       # ring process p: UDP base + p*8 .. (TCP ctrl base + p)
export EXP4_CTRL_BASE_PORT=8900
export EXP4_ROBOT_UDP=23900           # the robot's peer, on the robot node
export EXP4_ROBOT_CTRL=8990
export EXP4_SAC_PORT=8991             # SAC benchmark control port (localhost)
export EXP4_KSIZE=3
export EXP4_ALPHA=3
export EXP4_RPC_TIMEOUT=1.0
export EXP4_REFRESH_WAVE=8
export EXP4_HOST_MAX_LIFETIME=5400    # ring/peer/SAC processes self-exit after this

# Robot: the SAC learner and its peer share these CPUs (empty = the 3rd and 4th
# CPUs this job may use); the driver runs on EXP4_DRIVER_CPU (empty = the 5th).
export EXP4_ROBOT_CPUS=""
export EXP4_DRIVER_CPU=""
export EXP4_MATH_THREADS=2            # = WORKER_MATH_THREADS of the task2/exp1 robots

# Measurement: EXP4_REPEATS rounds, each running every condition once (order
# rotated per round); a window = EXP4_STEPS training steps (env step + update).
#   none : robot peer suspended (SIGSTOP) -> no overlay activity on the cores
#   idle : peer running, no DHT operations (the steady state of a robot)
#   rate : the robot issues publish+lookup pairs at EXP4_RATE ops/s
#   max  : back-to-back publish+lookup pairs (saturation upper bound)
export EXP4_CONDITIONS="none,idle,rate,max"
export EXP4_RATE=10
export EXP4_REPEATS=5
export EXP4_STEPS=3000
export EXP4_WARMUP_STEPS=1000         # SAC updates before the first window

# SAC knobs = the task2/exp1 robots (task2_config.sh / runner_base._worker_env).
export EXP4_SAC_ENV="MIN_BUFFER_FILL=1000 BUFFER_CAPACITY=100000 SAC_BATCH=256 \
UPDATES_PER_STEP=1 TASK2_ENV=Hopper-v4 SHARED_SEED=12345"

# Mode: bench = the windows above (driver.py); timeline = timeline.py, the
# overlay's runtime cost over a normal run: the learner trains nonstop, the
# robot migrates every EXP4_MIGRATE_EVERY s (its peer publishes the robot's
# bundle record and resolves it), every other robot in the ring migrates as
# often on average (so the robot's peer also routes for them), and the peer's
# CPU, memory and DHT traffic are sampled every second.
export EXP4_MODE=bench
export EXP4_TL_MINUTES=30             # whole minutes
export EXP4_MIGRATE_EVERY=120         # s between the robot's migrations
export EXP4_FIRST_MIGRATION=60        # s into the run
export EXP4_TL_CHUNK=1000             # training steps per sac_bench call (~9 s)

# Quick sanity run (~10 min):  ... run.sh -v OVR_EXP4_QUICK=1
if [[ -n "${OVR_EXP4_QUICK:-}" ]]; then
    export EXP4_RING=50
    export EXP4_REPEATS=1
    export EXP4_STEPS=300
    export EXP4_WARMUP_STEPS=200
    export EXP4_TL_MINUTES=3
    export EXP4_MIGRATE_EVERY=30
    export EXP4_FIRST_MIGRATION=15
fi
[[ -n "${OVR_EXP4_MODE:-}" ]] && export EXP4_MODE="$OVR_EXP4_MODE"
[[ -n "${OVR_EXP4_RING:-}" ]] && export EXP4_RING="$OVR_EXP4_RING"
[[ -n "${OVR_EXP4_REPEATS:-}" ]] && export EXP4_REPEATS="$OVR_EXP4_REPEATS"
[[ -n "${OVR_EXP4_STEPS:-}" ]] && export EXP4_STEPS="$OVR_EXP4_STEPS"
[[ -n "${OVR_EXP4_TL_MINUTES:-}" ]] && export EXP4_TL_MINUTES="$OVR_EXP4_TL_MINUTES"
[[ -n "${OVR_EXP4_MIGRATE_EVERY:-}" ]] && export EXP4_MIGRATE_EVERY="$OVR_EXP4_MIGRATE_EVERY"
# Ring, peer and learner must outlive setup (~10 min) plus the timeline.
if [[ "$EXP4_MODE" == "timeline" ]] && \
   (( EXP4_TL_MINUTES * 60 + 1800 > EXP4_HOST_MAX_LIFETIME )); then
    export EXP4_HOST_MAX_LIFETIME=$(( EXP4_TL_MINUTES * 60 + 1800 ))
fi
true
