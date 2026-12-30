#!/bin/bash
#MSUB -N task4
#MSUB -W group_list=hpc2-coe-users
#MSUB -l walltime=04:00:00
#MSUB -j oe
# Task4 — ICDCS re-run campaign on the new testbed: 1 coordinator + T4_N_WORKERS
# workers (default 4), 20 robots, bundle replicas r=2 on workers only, the
# destination drawn at migration time among the workers.
#
# One job = one study x a list of conditions x a list of seeds, run one after
# another on the same nodes (one full run ~1.2-1.5 h, so give walltime for it):
#   T4_STUDY      random | failpoint | alive | p1 | rvfail | precrash
#   T4_CONDITION  cond, a + list, or all (every condition of the study, see
#                 task4_logic.STUDY_CONDITIONS)
#   T4_SEED       0, 1, 2, or a + list (seed 0 = task3's crash delays and paths)
#
# NEVER run two jobs on the same nodes (Redis start-up and the final cleanup
# kill ALL your redis-server / apptainer / etcd there). The job refuses to start
# if your experiment processes already run on its nodes.
#
# Submit from the cluster head node (NEED = 1 + T4_N_WORKERS = 5):
#   NEED=5 cluster/tools/submit_free.sh cluster/task4/run.sh \
#       -v T4_STUDY=random,T4_CONDITION=dht_frl,T4_SEED=0
# Quick sanity run of every condition of a study (~10 min each):
#   NEED=5 cluster/tools/submit_free.sh cluster/task4/run.sh \
#       -v T4_STUDY=random,T4_CONDITION=all,OVR_T4_QUICK=1 -l walltime=02:30:00

set -uo pipefail
CLUSTER_ROOT="${CLUSTER_ROOT:-$HOME/cluster}"
HERE="$CLUSTER_ROOT/task4"
EXP1_DIR="$CLUSTER_ROOT/task3/exp1_source_failure"   # reused DHT host + net check

source "$CLUSTER_ROOT/common/cluster_config.sh"
source "$CLUSTER_ROOT/common/cluster_lib.sh"
source "$CLUSTER_ROOT/task2/common/task2_config.sh"
source "$HERE/common/task4_config.sh"
source "$HERE/common/t4_lib.sh"

case "$T4_STUDY" in
    random|failpoint|rvfail) STUDY_CONDS="dht_frl store_rv periodic dht_periodic tcp_scp app_cold app_warm cold_restart" ;;
    alive)            STUDY_CONDS="dht_frl store_rv periodic tcp_scp app_cold app_warm" ;;
    p1)               STUDY_CONDS="p1_gate_on p1_gate_off" ;;
    precrash)         STUDY_CONDS="store_rv periodic dht_periodic tcp_scp app_cold app_warm cold_restart" ;;
    *) echo "FATAL: T4_STUDY='$T4_STUDY' (random|failpoint|alive|p1|rvfail|precrash)"; exit 1 ;;
esac
if [[ "$T4_CONDITION" == all ]]; then
    read -r -a CONDS <<< "$STUDY_CONDS"
else
    IFS=',+' read -r -a CONDS <<< "$T4_CONDITION"
fi
IFS=',+' read -r -a SEEDS <<< "$T4_SEED"
USES_DHT=0; USES_STORE=0
for c in "${CONDS[@]}"; do
    case " $STUDY_CONDS $([[ $T4_STUDY != p1 ]] && echo dht_warm dht_warm2 store_warm) " in
        *" $c "*) ;;
        *) echo "FATAL: condition '$c' is not part of study $T4_STUDY ($STUDY_CONDS)"; exit 1 ;;
    esac
    [[ "$c" == dht_warm* ]] && export T4_DHT_DIVERSE=1
    case "$c" in dht_*|p1_*) USES_DHT=1 ;; store_*) USES_STORE=1 ;; esac
done

# dht_warm uses its own ring (host-diverse record placement): never mix it with
# another DHT condition in one job. "all" = the 8 original conditions.
if [[ "${T4_DHT_DIVERSE:-0}" == 1 ]]; then
    for c in "${CONDS[@]}"; do
        case "$c" in dht_frl|dht_periodic) echo "FATAL: run dht_warm and $c in separate jobs"; exit 1 ;; esac
    done
fi

NH=$((1 + T4_N_WORKERS))                      # hosts: coordinator + workers
export MIN_ALIVE_NODES=$NH
setup_run_dirs "${T4_STUDY}/${T4_CONDITION//,/+}_s${T4_SEED//,/+}"
BASE_LOG_DIR="$RUN_LOG_DIR"
STAMP="${PBS_JOBID:-$(date +%Y%m%d_%H%M%S)}"

HOSTS=(); WORKERS=(); DHT_PIDS=(); STORE_PIDS=()
DHT_PAT='[t]ask(3/exp1_source_failure|4/dht_diverse)/(exp1_dht_host|net_check)[.]py'
ETCD_PAT="[e]tcd --name t4e"

t4_cleanup() {
    # task4's own processes first (cleanup_all_nodes only knows task1/task2 names);
    # a cancelled job gets SIGTERM and then little time before SIGKILL.
    kill_pattern_on '[c]luster_app/task4/task4_worker[.]py' "${HOSTS[@]:-}"
    kill_pattern_on '[c]luster_app/task4/task4_flower_server[.]py' "${HOSTS[@]:-}"
    stop_mux
    kill_dht_hosts
    kill_store
    cleanup_all_nodes
    clean_containers "job end"
}

nodes_free_of_my_jobs() {
    local pat='[r]edis-server|[f]lower_server[.]py|[o]nline_sac_worker[.]py|[e]xp1_worker[.]py|[t]ask4_worker[.]py|[d]ht_ring_host[.]py|[e]xp1_dht_host[.]py|[e]tcd --name'
    local n out busy=0
    for n in $(sort -u "${PBS_NODEFILE:-/dev/null}" 2>/dev/null); do
        out=$(on_node "$n" "pgrep -u \$(id -u) -af '$pat' 2>/dev/null | head -3; true")
        if [[ $? -eq 255 ]]; then
            echo "  WARNING: could not check $n (ssh refused)" | tee -a "$RUNNER_LOG"
        elif [[ -n "$out" ]]; then
            echo "FATAL: ${n%%.*} already runs your experiment processes (another job?):" \
                | tee -a "$RUNNER_LOG"
            echo "$out" | sed 's/^/    /' | tee -a "$RUNNER_LOG"
            busy=1
        fi
    done
    [[ $busy -eq 0 ]] || { echo "Resubmit on other nodes (or clean leftovers first)." \
        | tee -a "$RUNNER_LOG"; return 1; }
}
preclean_nodes || { echo "FATAL: leftovers survive on this job's nodes" | tee -a "$RUNNER_LOG"; exit 1; }

trap 't4_cleanup; exit 130' INT
trap 't4_cleanup; exit 143' TERM
trap 't4_cleanup' EXIT

ssh_mesh() {   # every ordered pair of hosts must ssh (bundles are pulled node to node)
    local a b rc=0
    for a in "${HOSTS[@]}"; do
        for b in "${HOSTS[@]}"; do
            [[ "$a" == "$b" ]] && continue
            if on_node "$a" "for i in 1 2 3; do ssh -n -o BatchMode=yes -o ConnectTimeout=10 \
-o StrictHostKeyChecking=no $b true && exit 0; sleep 5; done; exit 1"; then
                echo "  ssh ${a%%.*} -> ${b%%.*}: ok" | tee -a "$RUNNER_LOG"
            else
                echo "  ssh ${a%%.*} -> ${b%%.*}: FAIL" | tee -a "$RUNNER_LOG"; rc=1
            fi
        done
    done
    return $rc
}

net_check() {   # UDP ring ports among workers + TCP control port on all hosts
    local last=$((EXP1_DHT_BASE_PORT + EXP1_DHT_NODES_PER_HOST - 1))
    local udp="$EXP1_DHT_BASE_PORT,$last" info="23000,23999"
    local h o rc=0 targets
    local -a nodes=() logs=() cmds=()
    DHT_PIDS=()
    for ((h = 0; h < NH; h++)); do
        nodes[$h]="${HOSTS[$h]}"
        logs[$h]="$RUN_LOG_DIR/netcheck_h${h}.log"
        cmds[$h]="python3 -u $EXP1_DIR/net_check.py serve --udp-ports $udp --udp-info $info \
--tcp-port $EXP1_CTRL_PORT --seconds 300"
        : > "${logs[$h]}"
        launch_host "${nodes[$h]}" "${logs[$h]}" "${cmds[$h]}"
        DHT_PIDS[$h]=$LAUNCH_PID
    done
    if ! wait_logs "net_check serving" DHT_PIDS nodes logs cmds; then kill_dht_hosts; return 1; fi
    for ((h = 0; h < NH; h++)); do
        targets=""
        for ((o = 0; o < NH; o++)); do
            [[ $o -eq $h ]] && continue
            if [[ $o -eq 0 ]]; then targets="$targets --target ${HOSTS[$o]}:$EXP1_CTRL_PORT,$REDIS_PORT"
            else targets="$targets --target ${HOSTS[$o]}:$EXP1_CTRL_PORT"; fi
        done
        on_node "${HOSTS[$h]}" "source $CONDA_BASE/bin/activate $CONDA_ENV && \
python3 -u $EXP1_DIR/net_check.py probe --udp-ports $udp --udp-info $info $targets" \
            2>&1 | tee -a "$RUNNER_LOG"
        [[ ${PIPESTATUS[0]} -ne 0 ]] && rc=1
    done
    kill_dht_hosts
    return $rc
}

# --------------------------------------------------------------------------- #
pick_alive_nodes || exit 1
HOSTS=("${ALIVE_NODES[@]:0:$NH}")
WORKERS=("${HOSTS[@]:1}")
if [[ ${#WORKERS[@]} -lt $T4_N_WORKERS ]]; then
    echo "FATAL: need $NH nodes (submit with NEED=$NH)" | tee -a "$RUNNER_LOG"; exit 1
fi
export T4_WORKERS="${WORKERS[*]}"
echo "Coordinator: $SERVER_NODE   Workers: ${WORKERS[*]}" | tee -a "$RUNNER_LOG"
# A stale Flower server / Redis on our ports would be shared silently (gRPC uses
# SO_REUSEPORT): robots then join the OLD server. Refuse instead.
busy_ports=$(on_node "$SERVER_NODE" "ss -ltn 2>/dev/null | grep -E ':($FLOWER_PORT|$REDIS_PORT)\\b' | head -3; true")
if [[ -n "$busy_ports" ]]; then
    echo "FATAL: ports $FLOWER_PORT/$REDIS_PORT already in use on $SERVER_NODE (leftover job?):" | tee -a "$RUNNER_LOG"
    echo "$busy_ports" | sed 's/^/    /' | tee -a "$RUNNER_LOG"
    exit 1
fi
start_redis_on_server || exit 1

source "$CONDA_BASE/bin/activate" "$CONDA_ENV"
export PYTHONUNBUFFERED=1
export PYTHONPATH="$CLUSTER_ROOT:${PYTHONPATH:-}"
export SERVER_NODE CLIENT_NODE_1 CLIENT_NODE_2
export REDIS_HOST="$SERVER_NODE"
echo ">>> Task4 study=$T4_STUDY conditions=(${CONDS[*]}) seeds=(${SEEDS[*]}) robots=$NUM_CLIENTS \
rounds=$TOTAL_FL_ROUNDS migrations=($MIGRATION_ROUNDS) workers=$T4_N_WORKERS replicas=$T4_REPLICAS" \
    | tee -a "$RUNNER_LOG"

for f in "$IMG_DIR/robot.sif" "$IMG_DIR/pylibs" "$TASK2_PYLIBS2"; do
    [[ -e "$f" ]] || { echo "FATAL: missing $f (task2 container setup)" | tee -a "$RUNNER_LOG"; exit 1; }
done
for n in "${HOSTS[@]}"; do
    if ! on_node "$n" "source $CONDA_BASE/bin/activate $CONDA_ENV && python3 -c 'import kademlia, redis' \
&& command -v apptainer >/dev/null && command -v rsync >/dev/null"; then
        echo "FATAL: kademlia/redis-py/apptainer/rsync missing on $n" | tee -a "$RUNNER_LOG"; exit 1
    fi
done
echo ">>> ssh mesh check" | tee -a "$RUNNER_LOG"
ssh_mesh || { echo "FATAL: some nodes cannot ssh to each other." | tee -a "$RUNNER_LOG"; exit 1; }
kill_dht_hosts; kill_store      # stale helpers from an earlier job
echo ">>> ssh masters per node pair (copies reuse them)" | tee -a "$RUNNER_LOG"
start_mux || { echo "FATAL: ssh masters not all answering (see lines above)" | tee -a "$RUNNER_LOG"; exit 1; }

if [[ $USES_DHT -eq 1 ]]; then
    echo ">>> network check: DHT UDP ports + TCP control/Redis ports" | tee -a "$RUNNER_LOG"
    net_check || { echo "FATAL: blocked ports (see BLOCKED lines)." | tee -a "$RUNNER_LOG"; exit 1; }
    start_dht || { echo "FATAL: DHT ring did not start" | tee -a "$RUNNER_LOG"; exit 1; }
fi
if [[ $USES_STORE -eq 1 ]]; then
    start_store || exit 1
fi

between_runs() {   # nothing of the previous run may survive on the reused nodes
    local tag="$1" n
    local wpat="^python3 [^ ]*task4_worker[.]py .* --run-tag ${tag}\$"
    local fpat='^python3 /cluster_app/task4/task4_flower_server[.]py$'
    for n in "${HOSTS[@]}"; do
        on_node "$n" "pkill -9 -u \$(id -u) -f '$wpat' 2>/dev/null; pkill -9 -u \$(id -u) -f '$fpat' 2>/dev/null; \
for i in \$(seq 1 15); do pgrep -u \$(id -u) -f '$wpat' >/dev/null || pgrep -u \$(id -u) -f '$fpat' >/dev/null || break; \
sleep 1; done; rm -rf /tmp/swiftbot_${tag}; true" || true
    done
    sleep 5
    clean_containers "after $tag"
}

RC=0
NRUNS=$(( ${#CONDS[@]} * ${#SEEDS[@]} ))
for s in "${SEEDS[@]}"; do
    export T4_SEED="$s" RUN_SEED="$s" SHARED_SEED=$((12345 + s))
    for c in "${CONDS[@]}"; do
        tag="t4_${T4_STUDY}_${c}_s${s}"
        export T4_CONDITION="$c" EXP1_CONDITION="$c" CONDITION="$tag"
        if [[ "$T4_STUDY" == rvfail ]]; then
            # the previous rvfail run killed part of the rendezvous on purpose:
            # every rvfail run starts from a full, fresh DHT ring / etcd cluster
            case "$c" in
                dht_*) kill_dht_hosts; start_dht || { RC=1; continue; } ;;
                store_*) kill_store; start_store || { RC=1; continue; } ;;
            esac
        fi
        case "$c" in
            dht_*|p1_*)
                if ! dht_alive; then
                    echo ">>> [$c s$s] DHT ring gone - restarting" | tee -a "$RUNNER_LOG"
                    kill_dht_hosts
                    start_dht || { echo "!!! [$c s$s] DHT did not restart; skipped" \
                        | tee -a "$RUNNER_LOG"; RC=1; continue; }
                fi ;;
            store_*)
                if ! store_alive; then
                    echo ">>> [$c s$s] store gone - restarting" | tee -a "$RUNNER_LOG"
                    kill_store
                    start_store || { RC=1; continue; }
                fi ;;
        esac
        if [[ $NRUNS -gt 1 ]]; then
            export RUN_LOG_DIR="$BASE_LOG_DIR/${c}_s${s}"
            mkdir -p "$RUN_LOG_DIR"
        fi
        export RESULTS_DIR="$RESULTS_ROOT/$T4_STUDY/$c/seed$s/$STAMP"
        mkdir -p "$RESULTS_DIR"
        echo ">>> [$T4_STUDY $c seed $s] runner start; results -> $RESULTS_DIR" | tee -a "$RUNNER_LOG"
        python3 -u "$HERE/task4_runner.py" 2>&1 | tee -a "$RUNNER_LOG"
        rc=${PIPESTATUS[0]}
        echo ">>> [$T4_STUDY $c seed $s] runner exited rc=$rc" | tee -a "$RUNNER_LOG"
        [[ $rc -ne 0 ]] && RC=$rc
        between_runs "$tag"
    done
done
echo ">>> Task4 finished: study=$T4_STUDY conditions=(${CONDS[*]}) seeds=(${SEEDS[*]}) rc=$RC" \
    | tee -a "$RUNNER_LOG"
exit "$RC"
