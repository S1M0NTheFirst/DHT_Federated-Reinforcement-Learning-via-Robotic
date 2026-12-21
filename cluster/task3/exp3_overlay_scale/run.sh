#!/bin/bash
#MSUB -N task3_exp3_overlay
#MSUB -W group_list=hpc2-coe-users
#MSUB -l walltime=03:00:00
#MSUB -j oe
# Exp3 — overlay cost vs number of clients. One Kademlia ring of N peers (one
# peer per robot) for each N in EXP3_SIZES, EXP3_TRIALS fresh rings per size.
# bench.py times publishes and lookups one at a time and records the hops
# (lookup rounds) and messages of each. No robots, no FL, no Redis.
# Peers run EXP3_PEERS_PER_PROC to a process at every N, so a bigger ring adds
# processes over all nodes instead of crowding one event loop.
#
# Submit from the cluster head node (5 nodes; 3 or 4 also work):
#   NEED=5 cluster/tools/submit_free.sh cluster/task3/exp3_overlay_scale/run.sh
# Quick sanity run (~5 min):
#   NEED=5 cluster/tools/submit_free.sh cluster/task3/exp3_overlay_scale/run.sh -v OVR_EXP3_QUICK=1
# Rerun only some sizes / trials:
#   NEED=5 cluster/tools/submit_free.sh cluster/task3/exp3_overlay_scale/run.sh -v OVR_EXP3_SIZES=400:800,OVR_EXP3_TRIALS=1
# Figure afterwards (any machine with the results copied back):
#   python3 cluster/task3/evaluation/make_exp3_figures.py

set -uo pipefail
CLUSTER_ROOT="${CLUSTER_ROOT:-$HOME/cluster}"
HERE="$CLUSTER_ROOT/task3/exp3_overlay_scale"
NETCHECK="$CLUSTER_ROOT/task3/exp2_dht_rendezvous/net_check.py"

source "$CLUSTER_ROOT/common/cluster_config.sh"
source "$CLUSTER_ROOT/common/cluster_lib.sh"
source "$CLUSTER_ROOT/task3/common/task3_config.sh"
source "$HERE/exp3_config.sh"

export MIN_ALIVE_NODES=3
setup_run_dirs "exp3_overlay_scale"

HOSTS=()
NODE_CMDS=()      # per node: "cmd > log & cmd > log & " for its processes
NODE_NPROCS=()    # per node: number of processes in NODE_CMDS
NODE_LOGS=()      # per node: launcher (ssh) log
LAUNCH_PIDS=()    # per node: local pid of the launcher
PROC_SPECS=()     # per process: node_index:host:ctrl_port, for bench.py

RING_PAT='[e]xp3_ring_host.py'
NETCHECK_PAT="[n]et_check.py serve --udp-ports $EXP3_DHT_BASE_PORT,"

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
# that node and wait until they are gone (the next ring reuses their ports).
# The [x] in each pattern keeps it from matching the remote shell running pkill.
# Match on `id -u`, not $USER: the user name is all digits (029822154), and
# pkill/pgrep read an all-digit -u value as a numeric UID, so -u $USER matched
# nothing and every ring/net_check process survived its cleanup.
kill_pattern() {
    on_node "${HOSTS[$1]}" "P='$2'; U=\$(id -u); pkill -u \$U -f \"\$P\" 2>/dev/null; \
for i in 1 2 3 4 5 6 7 8 9 10; do pgrep -u \$U -f \"\$P\" >/dev/null || exit 0; sleep 1; done; \
pkill -9 -u \$U -f \"\$P\" 2>/dev/null; sleep 1; true" || true
}

kill_launchers() {
    local p
    for p in "${LAUNCH_PIDS[@]:-}"; do
        [[ -n "$p" ]] && kill "$p" 2>/dev/null || true
    done
    LAUNCH_PIDS=()
}

kill_ring_hosts() {
    local h
    kill_launchers
    for h in "${!HOSTS[@]}"; do
        kill_pattern "$h" "$RING_PAT"
    done
}

# Only exp3's own processes: cleanup_all_nodes would also kill Redis and robot
# workers of any other job of ours that shares a node.
exp3_cleanup() {
    local h
    kill_launchers
    for h in "${!HOSTS[@]}"; do
        kill_pattern "$h" "$RING_PAT"
        kill_pattern "$h" "$NETCHECK_PAT"
    done
}
trap 'exp3_cleanup; exit 130' INT
trap 'exp3_cleanup; exit 143' TERM
trap 'exp3_cleanup' EXIT

# wait_launched <seconds> <log prefix> <marker> <pkill pattern>: wait until,
# on every node h, NODE_NPROCS[h] logs "<prefix>_h<h>_*.log" contain <marker>.
# A node whose launcher died first (sshd dropped the connection) is cleaned
# with <pkill pattern> and relaunched, up to 3 times; a process that crashed
# fails the wait at once.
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

# layout <N>: ceil(N / EXP3_PEERS_PER_PROC) processes, peers split evenly,
# process j on node j % #nodes. Process 0 (node 0) holds peer 0, the bootstrap.
# Sets NODE_CMDS / NODE_NPROCS / PROC_SPECS for start_ring.
layout() {
    local N="$1" label="$2"
    local NH=${#HOSTS[@]} ppp=$EXP3_PEERS_PER_PROC
    local nprocs=$(( (N + ppp - 1) / ppp ))
    local per=$((N / nprocs)) rem=$((N % nprocs)) off=0 j h p n_j log
    PROC_SPECS=()
    for h in "${!HOSTS[@]}"; do NODE_CMDS[$h]=""; NODE_NPROCS[$h]=0; done
    for ((j = 0; j < nprocs; j++)); do
        h=$((j % NH)); p=$((j / NH))
        n_j=$per
        (( j < rem )) && n_j=$((per + 1))
        log="$RUN_LOG_DIR/ring_${label}_h${h}_p${p}.log"
        NODE_CMDS[$h]+="python3 -u $HERE/exp3_ring_host.py --host-index $j \
--n-local $n_j --id-offset $off --base-port $((EXP3_DHT_BASE_PORT + p * ppp)) \
--ctrl-port $((EXP3_CTRL_BASE_PORT + p)) --bootstrap-host ${HOSTS[0]} \
--bootstrap-port $EXP3_DHT_BASE_PORT --ksize $EXP3_KSIZE --alpha $EXP3_ALPHA \
--rpc-timeout $EXP3_RPC_TIMEOUT --max-lifetime $EXP3_HOST_MAX_LIFETIME \
> $log 2>&1 < /dev/null & "
        NODE_NPROCS[$h]=$((NODE_NPROCS[h] + 1))
        PROC_SPECS+=("$h:${HOSTS[$h]}:$((EXP3_CTRL_BASE_PORT + p))")
        off=$((off + n_j))
    done
    echo ">>> ring ${label}: $N peers in $nprocs processes, per node" \
         "(${NODE_NPROCS[*]})" | tee -a "$RUNNER_LOG"
}

start_ring() {   # start_ring <N> <label>: returns once every process is up
    local N="$1" label="$2" h
    layout "$N" "$label"
    LAUNCH_PIDS=()
    # Node 0 first: it holds the bootstrap peer every other peer joins through.
    for h in "${!HOSTS[@]}"; do
        (( NODE_NPROCS[h] == 0 )) && continue
        NODE_LOGS[$h]="$RUN_LOG_DIR/launch_${label}_h${h}.log"
        : > "${NODE_LOGS[$h]}"
        launch_node "$h"
        (( h == 0 )) && sleep 2
    done
    wait_launched 180 "$RUN_LOG_DIR/ring_${label}" "control port" "$RING_PAT"
}

stop_ring() {   # bench.py sends `quit`; give the processes a moment, then force.
    local t p alive
    for t in {1..20}; do
        alive=0
        for p in "${LAUNCH_PIDS[@]:-}"; do
            [[ -n "$p" ]] && kill -0 "$p" 2>/dev/null && alive=1
        done
        [[ $alive -eq 0 ]] && break
        sleep 1
    done
    kill_ring_hosts
    sleep 1
}

# net_check: every node must reach the others on the lowest and highest UDP
# port the largest ring uses and on the control TCP port. Extra UDP ports are
# only reported, to tell a port rule from a full UDP block.
net_check() {
    local udp="$EXP3_DHT_BASE_PORT,$EXP3_TOP_PORT" info="23000,23999"
    local h o rc=0 targets
    for h in "${!HOSTS[@]}"; do
        NODE_CMDS[$h]="python3 -u $NETCHECK serve --udp-ports $udp --udp-info $info \
--tcp-port $EXP3_CTRL_BASE_PORT --seconds 300 > $RUN_LOG_DIR/netcheck_h${h}_serve.log 2>&1 < /dev/null & "
        NODE_NPROCS[$h]=1
        NODE_LOGS[$h]="$RUN_LOG_DIR/launch_netcheck_h${h}.log"
        : > "$RUN_LOG_DIR/netcheck_h${h}_serve.log"
        launch_node "$h"
    done
    if ! wait_launched 120 "$RUN_LOG_DIR/netcheck" "net_check serving" "$NETCHECK_PAT"; then
        exp3_cleanup
        return 1
    fi
    for h in "${!HOSTS[@]}"; do
        targets=""
        for o in "${!HOSTS[@]}"; do
            [[ $o -eq $h ]] && continue
            targets="$targets --target ${HOSTS[$o]}:$EXP3_CTRL_BASE_PORT"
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

run_bench() {   # run_bench <N> <trial>
    local specs
    specs=$(IFS=,; echo "${PROC_SPECS[*]}")
    python3 -u "$HERE/bench.py" --procs "$specs" --ring-size "$1" \
        --ksize "$EXP3_KSIZE" --trial "$2" --keys "$EXP3_KEYS" \
        --seed "$((1000 * $2 + $1))" --refresh-wave "$EXP3_REFRESH_WAVE" \
        --ready-timeout "$EXP3_READY_TIMEOUT" --idle "$EXP3_IDLE_S" \
        --out "$RESULTS_DIR" --quit-hosts \
        2>&1 | tee -a "$RUNNER_LOG"
    return "${PIPESTATUS[0]}"
}

# --------------------------------------------------------------------------- #
pick_alive_nodes || exit 1
HOSTS=("${ALIVE_NODES[@]}")
NH=${#HOSTS[@]}

# Highest UDP / TCP port the largest ring needs on one node.
MAX_N=0
for N in $EXP3_SIZES; do (( N > MAX_N )) && MAX_N=$N; done
MAX_PROCS_PER_NODE=$(( ( (MAX_N + EXP3_PEERS_PER_PROC - 1) / EXP3_PEERS_PER_PROC + NH - 1) / NH ))
export EXP3_TOP_PORT=$((EXP3_DHT_BASE_PORT + MAX_PROCS_PER_NODE * EXP3_PEERS_PER_PROC - 1))
echo ">>> $NH nodes: ${HOSTS[*]}" | tee -a "$RUNNER_LOG"
echo ">>> largest ring ($MAX_N): up to $MAX_PROCS_PER_NODE processes per node, UDP" \
     "$EXP3_DHT_BASE_PORT..$EXP3_TOP_PORT, TCP $EXP3_CTRL_BASE_PORT..$((EXP3_CTRL_BASE_PORT + MAX_PROCS_PER_NODE - 1))" \
    | tee -a "$RUNNER_LOG"
if (( EXP3_TOP_PORT > 23999 )); then
    echo "FATAL: UDP port $EXP3_TOP_PORT is outside the open 23000-24000 range;" \
         "use more nodes or fewer clients" | tee -a "$RUNNER_LOG"
    exit 1
fi

source "$CONDA_BASE/bin/activate" "$CONDA_ENV"
export PYTHONUNBUFFERED=1

RESULTS_DIR="$RESULTS_ROOT/exp3_overlay_scale/${PBS_JOBID:-$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$RESULTS_DIR"
echo ">>> Exp3 results -> $RESULTS_DIR" | tee -a "$RUNNER_LOG"

# Preflight: kademlia importable on every node.
for n in "${HOSTS[@]}"; do
    if ! on_node "$n" "source $CONDA_BASE/bin/activate $CONDA_ENV && python3 -c 'import kademlia'"; then
        echo "FATAL: kademlia missing in conda env '$CONDA_ENV' on $n" | tee -a "$RUNNER_LOG"
        exit 1
    fi
done
exp3_cleanup   # stale processes from an earlier exp3 job on these nodes

echo ">>> network check: UDP ring ports + TCP control port between nodes" | tee -a "$RUNNER_LOG"
if ! net_check; then
    echo "FATAL: the nodes cannot reach each other on the ports above (see BLOCKED lines)." \
        | tee -a "$RUNNER_LOG"
    exit 1
fi
echo ">>> network check passed" | tee -a "$RUNNER_LOG"

FAILED=0
echo ">>> sizes=($EXP3_SIZES) trials=$EXP3_TRIALS k=$EXP3_KSIZE keys=$EXP3_KEYS" \
     "peers/process=$EXP3_PEERS_PER_PROC" | tee -a "$RUNNER_LOG"
# Trial-major order: if the job dies, every size already has a trial.
for T in $(seq 1 "$EXP3_TRIALS"); do
    for N in $EXP3_SIZES; do
        echo ">>> [trial $T] N=$N" | tee -a "$RUNNER_LOG"
        if start_ring "$N" "n${N}_t${T}"; then
            run_bench "$N" "$T" || FAILED=$((FAILED + 1))
        else
            FAILED=$((FAILED + 1))
        fi
        stop_ring
    done
done

echo ">>> Exp3 finished: $FAILED failed ring(s). Results: $RESULTS_DIR" | tee -a "$RUNNER_LOG"
[[ $FAILED -eq 0 ]]
