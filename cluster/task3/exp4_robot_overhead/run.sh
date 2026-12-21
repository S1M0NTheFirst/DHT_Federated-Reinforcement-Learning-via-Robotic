#!/bin/bash
#MSUB -N task3_exp4_robot
#MSUB -W group_list=hpc2-coe-users
#MSUB -l walltime=02:00:00
#MSUB -j oe
# Exp4 — runtime overhead of the overlay on a robot. On the job's own node (the
# "robot"), the task2 SAC learner (sac_bench.py in robot.sif) and the robot's
# DHT peer are pinned to the same EXP4_ROBOT_CPUS; a ring of EXP4_RING peers
# runs on the other nodes. driver.py times training windows with the peer
# suspended / idle / under DHT load (see exp4_config.sh).
#
# Submit from the cluster head node (3 nodes, ideally with no other jobs):
#   WORKING_NODES="nA nB nC" NEED=3 cluster/tools/submit_free.sh cluster/task3/exp4_robot_overhead/run.sh
# Quick sanity run (~10 min):
#   ... run.sh -v OVR_EXP4_QUICK=1
# Timeline mode (timeline.py: 30 min of normal operation with migrations, the
# peer's CPU/memory/traffic every second) instead of the benchmark windows:
#   ... run.sh -v OVR_EXP4_MODE=timeline          (quick: ,OVR_EXP4_QUICK=1)
# Summary afterwards:
#   python3 cluster/task3/evaluation/make_exp4_figures.py

set -uo pipefail
CLUSTER_ROOT="${CLUSTER_ROOT:-$HOME/cluster}"
HERE="$CLUSTER_ROOT/task3/exp4_robot_overhead"
NETCHECK="$CLUSTER_ROOT/task3/exp2_dht_rendezvous/net_check.py"

source "$CLUSTER_ROOT/common/cluster_config.sh"
source "$CLUSTER_ROOT/common/cluster_lib.sh"
source "$CLUSTER_ROOT/task2/common/task2_config.sh"   # TASK2_PYLIBS2 (robot.sif mujoco layer)
source "$CLUSTER_ROOT/task3/common/task3_config.sh"   # after task2: task3 log/result roots
source "$HERE/exp4_config.sh"

export MIN_ALIVE_NODES=3
setup_run_dirs "exp4_robot_overhead"

HOSTS=()
RING_IDX=()       # HOSTS indices of the ring nodes (every node but this one)
ROBOT_IDX=-1      # HOSTS index of this node, the robot
NODE_CMDS=()      # per node: "cmd > log & cmd > log & " for its ring processes
NODE_NPROCS=()
NODE_LOGS=()
LAUNCH_PIDS=()
PROC_SPECS=()     # per ring process: node_index:host:ctrl_port, for driver.py
SAC_PID=""
PEER_PID=""

RING_PAT='[e]xp4_ring_host.py'
SAC_PAT='[s]ac_bench.py'
NETCHECK_PAT="[n]et_check.py serve --udp-ports $EXP4_DHT_BASE_PORT,"

is_self() {
    local n="$1" f s
    f=$(hostname -f); s=$(hostname -s)
    [[ "$n" == "$f" || "$n" == "$s" || "$n" == "$s."* ]]
}

on_node() {   # on_node <node> <command...>  (this cluster can't ssh to itself)
    local n="$1"; shift
    if is_self "$n"; then
        bash -c "$*"
        return
    fi
    # sshd on these nodes sometimes drops a connection at once when several
    # arrive close together; exit 255 means ssh itself failed, so retry.
    local attempt rc
    for attempt in 1 2 3 4; do
        ssh -n -o BatchMode=yes -o ConnectTimeout=10 -o StrictHostKeyChecking=no "$n" "$*"
        rc=$?
        [[ $rc -ne 255 ]] && return $rc
        sleep $((attempt * 5))
    done
    return 255
}

# launch_node <host index>: start that node's processes (NODE_CMDS) under one
# tracked launcher that waits for them; sets LAUNCH_PIDS[index].
launch_node() {
    local h="$1" node="${HOSTS[$1]}"
    local cmd="source $CONDA_BASE/bin/activate $CONDA_ENV && export PYTHONUNBUFFERED=1 \
&& { ${NODE_CMDS[$h]} wait; }"
    if is_self "$node"; then
        bash -c "$cmd" >> "${NODE_LOGS[$h]}" 2>&1 < /dev/null &
    else
        ssh -o BatchMode=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=3 \
            -o ConnectTimeout=10 -o StrictHostKeyChecking=no -n "$node" "$cmd" \
            >> "${NODE_LOGS[$h]}" 2>&1 < /dev/null &
    fi
    LAUNCH_PIDS[$h]=$!
}

# kill_pattern <host index> <pkill -f pattern>: kill our matching processes on
# that node and wait until they are gone. The [x] keeps the pattern from
# matching the shell running pkill; `id -u`, not $USER, because the user name
# is all digits and pkill reads an all-digit -u value as a numeric UID.
kill_pattern() {
    on_node "${HOSTS[$1]}" "P='$2'; U=\$(id -u); pkill -u \$U -f \"\$P\" 2>/dev/null; \
for i in 1 2 3 4 5 6 7 8 9 10; do pgrep -u \$U -f \"\$P\" >/dev/null || exit 0; sleep 1; done; \
pkill -9 -u \$U -f \"\$P\" 2>/dev/null; sleep 1; true" || true
}

kill_launchers() {
    local p
    for p in "${LAUNCH_PIDS[@]:-}" $SAC_PID $PEER_PID; do
        [[ -n "$p" ]] && kill "$p" 2>/dev/null || true
    done
    LAUNCH_PIDS=()
}

# Only exp4's own processes (cleanup_all_nodes would also kill other jobs').
exp4_cleanup() {
    local h
    kill_launchers
    for h in "${!HOSTS[@]}"; do
        kill_pattern "$h" "$RING_PAT"
        kill_pattern "$h" "$NETCHECK_PAT"
    done
    (( ROBOT_IDX >= 0 )) && kill_pattern "$ROBOT_IDX" "$SAC_PAT"
    SAC_PID=""; PEER_PID=""
}
trap 'exp4_cleanup; exit 130' INT
trap 'exp4_cleanup; exit 143' TERM
trap 'exp4_cleanup' EXIT

# wait_launched <seconds> <log prefix> <marker> <pkill pattern>: wait until,
# on every node h, NODE_NPROCS[h] logs "<prefix>_h<h>_*.log" contain <marker>;
# relaunch a node whose launcher died first (up to 3 times); fail at once on a
# crashed process.
wait_launched() {
    local secs="$1" prefix="$2" marker="$3" pat="$4"
    local -a tries=()
    local t h up pending crashed
    for h in "${!HOSTS[@]}"; do tries[$h]=0; done
    for t in $(seq 1 "$secs"); do
        pending=0
        for h in "${!HOSTS[@]}"; do
            (( NODE_NPROCS[h] == 0 )) && continue
            up=$(grep -l "$marker" "${prefix}_h${h}_"*.log 2>/dev/null | wc -l)
            (( up >= NODE_NPROCS[h] )) && continue
            pending=1
            crashed=$(grep -l "Traceback" "${prefix}_h${h}_"*.log 2>/dev/null | head -1)
            if [[ -n "$crashed" ]]; then
                echo "!!! node $h (${HOSTS[$h]}): a process crashed ($crashed):" \
                    | tee -a "$RUNNER_LOG"
                tail -5 "$crashed" | sed 's/^/    /' | tee -a "$RUNNER_LOG"
                return 1
            fi
            kill -0 "${LAUNCH_PIDS[$h]}" 2>/dev/null && continue
            if (( tries[h] >= 3 )); then
                echo "!!! node $h (${HOSTS[$h]}): $up of ${NODE_NPROCS[$h]} processes" \
                     "started; last launcher lines:" | tee -a "$RUNNER_LOG"
                tail -3 "${NODE_LOGS[$h]}" | sed 's/^/    /' | tee -a "$RUNNER_LOG"
                return 1
            fi
            tries[h]=$((tries[h] + 1))
            echo ">>> relaunching node $h (${HOSTS[$h]}), attempt $((tries[h] + 1))" \
                | tee -a "$RUNNER_LOG"
            kill_pattern "$h" "$pat"
            sleep $((tries[h] * 5))
            launch_node "$h"
        done
        [[ $pending -eq 0 ]] && return 0
        sleep 1
    done
    echo "!!! processes did not start within ${secs}s" | tee -a "$RUNNER_LOG"
    return 1
}

# wait_log <seconds> <log> <marker> <pid> <what>: wait for one local process.
wait_log() {
    local secs="$1" log="$2" marker="$3" pid="$4" what="$5" t
    for t in $(seq 1 "$secs"); do
        grep -q "$marker" "$log" 2>/dev/null && return 0
        if grep -q "Traceback" "$log" 2>/dev/null || ! kill -0 "$pid" 2>/dev/null; then
            echo "!!! $what failed to start; last lines of $log:" | tee -a "$RUNNER_LOG"
            tail -8 "$log" | sed 's/^/    /' | tee -a "$RUNNER_LOG"
            return 1
        fi
        sleep 1
    done
    echo "!!! $what not up within ${secs}s" | tee -a "$RUNNER_LOG"
    return 1
}

# layout: EXP4_RING peers in ceil(N/8) processes over the ring nodes, process
# j on ring node j % #ring nodes; process 0 holds peer 0, the bootstrap.
layout() {
    local N=$EXP4_RING NR=${#RING_IDX[@]} ppp=$EXP4_PEERS_PER_PROC
    local nprocs=$(( (N + ppp - 1) / ppp ))
    local per=$((N / nprocs)) rem=$((N % nprocs)) off=0 j h p n_j log
    PROC_SPECS=()
    for h in "${!HOSTS[@]}"; do NODE_CMDS[$h]=""; NODE_NPROCS[$h]=0; done
    for ((j = 0; j < nprocs; j++)); do
        h=${RING_IDX[$((j % NR))]}; p=$((j / NR))
        n_j=$per
        (( j < rem )) && n_j=$((per + 1))
        log="$RUN_LOG_DIR/ring_h${h}_p${p}.log"
        NODE_CMDS[$h]+="python3 -u $HERE/exp4_ring_host.py --host-index $j \
--n-local $n_j --id-offset $off --base-port $((EXP4_DHT_BASE_PORT + p * ppp)) \
--ctrl-port $((EXP4_CTRL_BASE_PORT + p)) --bootstrap-host $BOOT_HOST \
--bootstrap-port $EXP4_DHT_BASE_PORT --ksize $EXP4_KSIZE --alpha $EXP4_ALPHA \
--rpc-timeout $EXP4_RPC_TIMEOUT --max-lifetime $EXP4_HOST_MAX_LIFETIME \
> $log 2>&1 < /dev/null & "
        NODE_NPROCS[$h]=$((NODE_NPROCS[h] + 1))
        PROC_SPECS+=("$h:${HOSTS[$h]}:$((EXP4_CTRL_BASE_PORT + p))")
        off=$((off + n_j))
    done
    echo ">>> ring: $N peers in $nprocs processes, per node (${NODE_NPROCS[*]})" \
        | tee -a "$RUNNER_LOG"
}

start_ring() {
    local h
    layout
    LAUNCH_PIDS=()
    for h in "${RING_IDX[@]}"; do      # the bootstrap node first
        NODE_LOGS[$h]="$RUN_LOG_DIR/launch_ring_h${h}.log"
        : > "${NODE_LOGS[$h]}"
        launch_node "$h"
        (( h == RING_IDX[0] )) && sleep 2
    done
    wait_launched 180 "$RUN_LOG_DIR/ring" "control port" "$RING_PAT"
}

# The robot's own DHT peer: one peer, pinned to the learner's CPUs.
start_robot_peer() {
    local log="$RUN_LOG_DIR/robot_peer.log"
    : > "$log"
    taskset -c "$ROBOT_CPUS" python3 -u "$HERE/exp4_ring_host.py" --host-index 9999 \
        --n-local 1 --id-offset "$EXP4_RING" --base-port "$EXP4_ROBOT_UDP" \
        --ctrl-port "$EXP4_ROBOT_CTRL" --bootstrap-host "$BOOT_HOST" \
        --bootstrap-port "$EXP4_DHT_BASE_PORT" --ksize "$EXP4_KSIZE" \
        --alpha "$EXP4_ALPHA" --rpc-timeout "$EXP4_RPC_TIMEOUT" \
        --max-lifetime "$EXP4_HOST_MAX_LIFETIME" > "$log" 2>&1 < /dev/null &
    PEER_PID=$!
    wait_log 120 "$log" "control port" "$PEER_PID" "robot peer"
}

# The SAC learner in robot.sif, same knobs and math threads as the exp1 robots,
# pinned to the robot CPUs (apptainer inherits the affinity).
start_sac() {
    local log="$RUN_LOG_DIR/sac.log" prefix="" kv
    : > "$log"
    for kv in PYTHONPATH=/pylibs2:/pylibs:/cluster_app/task2/worker \
              CUDA_VISIBLE_DEVICES= PYTHONUNBUFFERED=1 \
              OMP_NUM_THREADS=$EXP4_MATH_THREADS OPENBLAS_NUM_THREADS=$EXP4_MATH_THREADS \
              MKL_NUM_THREADS=$EXP4_MATH_THREADS $EXP4_SAC_ENV; do
        prefix+="APPTAINERENV_$kv SINGULARITYENV_$kv "
    done
    taskset -c "$ROBOT_CPUS" bash -c "exec env $prefix apptainer exec \
--bind $CLUSTER_ROOT:/cluster_app --bind $IMG_DIR/pylibs:/pylibs \
--bind $TASK2_PYLIBS2:/pylibs2 $IMG_DIR/robot.sif \
python3 /cluster_app/task3/exp4_robot_overhead/sac_bench.py --port $EXP4_SAC_PORT \
--warmup-steps $EXP4_WARMUP_STEPS --max-lifetime $EXP4_HOST_MAX_LIFETIME" \
        > "$log" 2>&1 < /dev/null &
    SAC_PID=$!
}

# net_check: every node must reach the others on the lowest and highest ring
# UDP port, the robot peer's UDP port and the ring control TCP port.
net_check() {
    local udp="$EXP4_DHT_BASE_PORT,$EXP4_TOP_PORT,$EXP4_ROBOT_UDP" info="23000,23999"
    local h o rc=0 targets
    for h in "${!HOSTS[@]}"; do
        NODE_CMDS[$h]="python3 -u $NETCHECK serve --udp-ports $udp --udp-info $info \
--tcp-port $EXP4_CTRL_BASE_PORT --seconds 300 > $RUN_LOG_DIR/netcheck_h${h}_serve.log 2>&1 < /dev/null & "
        NODE_NPROCS[$h]=1
        NODE_LOGS[$h]="$RUN_LOG_DIR/launch_netcheck_h${h}.log"
        : > "$RUN_LOG_DIR/netcheck_h${h}_serve.log"
        launch_node "$h"
    done
    if ! wait_launched 120 "$RUN_LOG_DIR/netcheck" "net_check serving" "$NETCHECK_PAT"; then
        exp4_cleanup
        return 1
    fi
    for h in "${!HOSTS[@]}"; do
        targets=""
        for o in "${!HOSTS[@]}"; do
            [[ $o -eq $h ]] && continue
            targets="$targets --target ${HOSTS[$o]}:$EXP4_CTRL_BASE_PORT"
        done
        on_node "${HOSTS[$h]}" "source $CONDA_BASE/bin/activate $CONDA_ENV && \
python3 -u $NETCHECK probe --udp-ports $udp --udp-info $info $targets" \
            2>&1 | tee -a "$RUNNER_LOG"
        [[ ${PIPESTATUS[0]} -ne 0 ]] && rc=1
    done
    kill_launchers
    for h in "${!HOSTS[@]}"; do
        kill_pattern "$h" "$NETCHECK_PAT"
    done
    return $rc
}

run_driver() {
    local specs
    specs=$(IFS=,; echo "${PROC_SPECS[*]}")
    if [[ "$EXP4_MODE" == "timeline" ]]; then
        taskset -c "$DRIVER_CPU" python3 -u "$HERE/timeline.py" --ring-procs "$specs" \
            --ring-size "$EXP4_RING" --robot-peer "127.0.0.1:$EXP4_ROBOT_CTRL" \
            --sac "127.0.0.1:$EXP4_SAC_PORT" --minutes "$EXP4_TL_MINUTES" \
            --migrate-every "$EXP4_MIGRATE_EVERY" --first-migration "$EXP4_FIRST_MIGRATION" \
            --chunk-steps "$EXP4_TL_CHUNK" \
            --ksize "$EXP4_KSIZE" --refresh-wave "$EXP4_REFRESH_WAVE" \
            --robot-cpus "$ROBOT_CPUS" --driver-cpu "$DRIVER_CPU" \
            --out "$RESULTS_DIR" --quit-hosts 2>&1 | tee -a "$RUNNER_LOG"
        return "${PIPESTATUS[0]}"
    fi
    taskset -c "$DRIVER_CPU" python3 -u "$HERE/driver.py" --ring-procs "$specs" \
        --ring-size "$EXP4_RING" --robot-peer "127.0.0.1:$EXP4_ROBOT_CTRL" \
        --sac "127.0.0.1:$EXP4_SAC_PORT" --conditions "$EXP4_CONDITIONS" \
        --rate "$EXP4_RATE" --repeats "$EXP4_REPEATS" --steps "$EXP4_STEPS" \
        --ksize "$EXP4_KSIZE" --refresh-wave "$EXP4_REFRESH_WAVE" \
        --robot-cpus "$ROBOT_CPUS" --driver-cpu "$DRIVER_CPU" \
        --out "$RESULTS_DIR" --quit-hosts 2>&1 | tee -a "$RUNNER_LOG"
    return "${PIPESTATUS[0]}"
}

# --------------------------------------------------------------------------- #
pick_alive_nodes || exit 1
HOSTS=("${ALIVE_NODES[@]}")
for h in "${!HOSTS[@]}"; do
    if is_self "${HOSTS[$h]}"; then ROBOT_IDX=$h; else RING_IDX+=("$h"); fi
done
if (( ROBOT_IDX < 0 || ${#RING_IDX[@]} < 1 )); then
    echo "FATAL: need this node plus at least one other (got ${HOSTS[*]})" | tee -a "$RUNNER_LOG"
    exit 1
fi
BOOT_HOST="${HOSTS[${RING_IDX[0]}]}"

source "$CONDA_BASE/bin/activate" "$CONDA_ENV"
export PYTHONUNBUFFERED=1

# Robot CPUs: the 3rd and 4th CPUs this job may use (CPU 0 takes interrupts);
# the driver gets the 5th, so it never competes with the robot.
read -r AUTO_ROBOT AUTO_DRIVER < <(python3 -c "import os; c = sorted(os.sched_getaffinity(0)); \
print(','.join(map(str, c[2:2 + $EXP4_MATH_THREADS])), c[2 + $EXP4_MATH_THREADS])")
ROBOT_CPUS="${EXP4_ROBOT_CPUS:-$AUTO_ROBOT}"
DRIVER_CPU="${EXP4_DRIVER_CPU:-$AUTO_DRIVER}"
if [[ -z "$ROBOT_CPUS" || -z "$DRIVER_CPU" ]]; then
    echo "FATAL: this job may use too few CPUs to pin the robot ($(taskset -pc $$))" \
        | tee -a "$RUNNER_LOG"
    exit 1
fi

NPROCS=$(( (EXP4_RING + EXP4_PEERS_PER_PROC - 1) / EXP4_PEERS_PER_PROC ))
PER_NODE=$(( (NPROCS + ${#RING_IDX[@]} - 1) / ${#RING_IDX[@]} ))
export EXP4_TOP_PORT=$((EXP4_DHT_BASE_PORT + PER_NODE * EXP4_PEERS_PER_PROC - 1))
echo ">>> robot node: ${HOSTS[$ROBOT_IDX]} (learner + peer on CPUs $ROBOT_CPUS, driver" \
     "on CPU $DRIVER_CPU); ring nodes: $(for h in "${RING_IDX[@]}"; do echo -n "${HOSTS[$h]} "; done)" \
    | tee -a "$RUNNER_LOG"
echo ">>> ring of $EXP4_RING: up to $PER_NODE processes per ring node, UDP" \
     "$EXP4_DHT_BASE_PORT..$EXP4_TOP_PORT; robot peer UDP $EXP4_ROBOT_UDP" | tee -a "$RUNNER_LOG"
if (( EXP4_TOP_PORT >= EXP4_ROBOT_UDP || EXP4_ROBOT_UDP > 23999 )); then
    echo "FATAL: UDP ports outside the open 23000-24000 range or overlapping" | tee -a "$RUNNER_LOG"
    exit 1
fi

RESULTS_DIR="$RESULTS_ROOT/exp4_robot_overhead/${PBS_JOBID:-$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$RESULTS_DIR"
echo ">>> Exp4 results -> $RESULTS_DIR" | tee -a "$RUNNER_LOG"

# Preflight: robot image on this node, kademlia + taskset everywhere.
for f in "$IMG_DIR/robot.sif" "$IMG_DIR/pylibs" "$TASK2_PYLIBS2"; do
    [[ -e "$f" ]] || { echo "FATAL: missing $f" | tee -a "$RUNNER_LOG"; exit 1; }
done
for n in "${HOSTS[@]}"; do
    if ! on_node "$n" "source $CONDA_BASE/bin/activate $CONDA_ENV && python3 -c 'import kademlia' && command -v taskset >/dev/null"; then
        echo "FATAL: kademlia or taskset missing on $n" | tee -a "$RUNNER_LOG"
        exit 1
    fi
done
exp4_cleanup   # stale processes from an earlier exp4 job on these nodes

echo ">>> network check" | tee -a "$RUNNER_LOG"
if ! net_check; then
    echo "FATAL: the nodes cannot reach each other on the ports above." | tee -a "$RUNNER_LOG"
    exit 1
fi
echo ">>> network check passed" | tee -a "$RUNNER_LOG"

# The learner takes a while (imports, buffer fill, warm-up): start it first.
start_sac
echo ">>> SAC learner starting (pid $SAC_PID, log sac.log)" | tee -a "$RUNNER_LOG"
start_ring || exit 1
start_robot_peer || exit 1
wait_log 900 "$RUN_LOG_DIR/sac.log" "sac_bench listening" "$SAC_PID" "SAC learner" || exit 1
grep "sac_bench ready" "$RUN_LOG_DIR/sac.log" | tee -a "$RUNNER_LOG"

run_driver
RC=$?
echo ">>> Exp4 finished (driver exit $RC). Results: $RESULTS_DIR" | tee -a "$RUNNER_LOG"
exit $RC
