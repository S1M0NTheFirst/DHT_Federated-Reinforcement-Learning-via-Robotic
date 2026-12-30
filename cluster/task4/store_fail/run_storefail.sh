#!/bin/bash
#MSUB -N task4_storefail
#MSUB -W group_list=hpc2-coe-users
#MSUB -l walltime=02:00:00
#MSUB -j oe
# E7 — measured bundle recovery under host failures on the task4 testbed
# (1 coordinator + 4 workers). For every failure set of up to SF_MAX_FAILED
# hosts (all subsets, coordinator included), a fresh DHT ring (workers), a
# fresh 3-member etcd (workers 0-2) and a fresh central Redis (coordinator)
# each hold SF_RECORDS bundles; the hosts fail; a surviving worker looks every
# bundle up and pulls it. Rows -> results/store_fail/<stamp>/storefail.csv
#
#   NEED=5 cluster/tools/submit_free.sh cluster/task4/store_fail/run_storefail.sh
#   (quick: -v SF_MAX_FAILED=1,SF_RECORDS=5)
# New design (dht_warm): add -v T4_DHT_DIVERSE=1 (records on 3 different
# machines); its rows are then labelled dht_warm instead of dht_frl.

set -uo pipefail
CLUSTER_ROOT="${CLUSTER_ROOT:-$HOME/cluster}"
HERE="$CLUSTER_ROOT/task4"
EXP1_DIR="$CLUSTER_ROOT/task3/exp1_source_failure"
source "$CLUSTER_ROOT/common/cluster_config.sh"
source "$CLUSTER_ROOT/common/cluster_lib.sh"
source "$CLUSTER_ROOT/task2/common/task2_config.sh"
source "$HERE/common/task4_config.sh"
source "$HERE/common/t4_lib.sh"

export T4_STORE_BACKEND=etcd
export T4_DHT_DIVERSE="${T4_DHT_DIVERSE:-0}"
export T4_CENTRAL_PORT=7290
SF_MAX_FAILED="${SF_MAX_FAILED:-3}"
SF_RECORDS="${SF_RECORDS:-20}"
SF_MB="${SF_MB:-8}"

NH=$((1 + T4_N_WORKERS))
export MIN_ALIVE_NODES=$NH
setup_run_dirs "store_fail"
preclean_nodes || { echo "FATAL: leftovers survive on this job's nodes" | tee -a "$RUNNER_LOG"; exit 1; }
STAMP="${PBS_JOBID:-$(date +%Y%m%d_%H%M%S)}"
OUT_DIR="$RESULTS_ROOT/store_fail/$STAMP"
mkdir -p "$OUT_DIR"
HOSTS=(); WORKERS=(); DHT_PIDS=(); STORE_PIDS=(); CENTRAL_PID=""
DHT_PAT='[t]ask(3/exp1_source_failure|4/dht_diverse)/(exp1_dht_host|net_check)[.]py'
ETCD_PAT="[e]tcd --name t4e"

kill_central() {
    [[ -n "$CENTRAL_PID" ]] && kill "$CENTRAL_PID" 2>/dev/null
    CENTRAL_PID=""
    pkill -9 -u "$(id -u)" -f "[r]edis-server .*:$T4_CENTRAL_PORT" 2>/dev/null || true
}
reset_all() {
    kill_dht_hosts; kill_store; kill_central
    local n
    for n in "${HOSTS[@]}"; do
        on_node "$n" "rm -rf /tmp/t4_storefail /tmp/t4_storefail.failed /tmp/t4_storefail_fetch; true" || true
    done
}
trap 'reset_all; stop_mux; cleanup_all_nodes' EXIT

pick_alive_nodes || exit 1
HOSTS=("${ALIVE_NODES[@]:0:$NH}")
WORKERS=("${HOSTS[@]:1}")
[[ ${#WORKERS[@]} -ge $T4_N_WORKERS ]] || { echo "FATAL: need NEED=$NH nodes"; exit 1; }
export T4_WORKERS="${WORKERS[*]}" SERVER_NODE
# The central Redis is started locally, so this script must run on the coordinator
# (the lowest-numbered node): list the nodes in ascending order at submit time.
is_self "$SERVER_NODE" || { echo "FATAL: job runs on $(hostname -s), coordinator is $SERVER_NODE; \
submit the nodes in ascending order" | tee -a "$RUNNER_LOG"; exit 1; }
source "$CONDA_BASE/bin/activate" "$CONDA_ENV"
export PYTHONUNBUFFERED=1 PYTHONPATH="$CLUSTER_ROOT:${PYTHONPATH:-}"
echo ">>> store_fail: coordinator=$SERVER_NODE workers=${WORKERS[*]} max_failed=$SF_MAX_FAILED \
records=$SF_RECORDS bundle=${SF_MB}MB dht_diverse=$T4_DHT_DIVERSE -> $OUT_DIR" | tee -a "$RUNNER_LOG"

# Every subset of hosts of size 0..SF_MAX_FAILED.
mapfile -t SETS < <(python3 - "$SF_MAX_FAILED" "${HOSTS[@]}" <<'EOF'
import itertools, sys
k, hosts = int(sys.argv[1]), sys.argv[2:]
for n in range(k + 1):
    for c in itertools.combinations(hosts, n):
        print(" ".join(c))
EOF
)
echo ">>> ${#SETS[@]} failure sets" | tee -a "$RUNNER_LOG"
start_mux

trial=0
reset_all
for F in "${SETS[@]}"; do
    trial=$((trial + 1))
    echo ">>> trial $trial: failed = [${F}]" | tee -a "$RUNNER_LOG"
    redis-server --bind 0.0.0.0 --port "$T4_CENTRAL_PORT" --protected-mode no --save '' \
        --appendonly no --dir "$RUN_LOG_DIR" > "$RUN_LOG_DIR/central_redis.log" 2>&1 < /dev/null &
    CENTRAL_PID=$!
    if ! start_dht || ! start_store; then
        echo "!!! trial $trial: services did not start; skipped" | tee -a "$RUNNER_LOG"
        reset_all; continue
    fi
    st="$OUT_DIR/state_$trial.json"
    python3 "$HERE/store_fail/storefail_bench.py" publish --state "$st" --records "$SF_RECORDS" \
        --mb "$SF_MB" --seed "$trial" 2>&1 | tee -a "$RUNNER_LOG"
    [[ -s "$st" ]] || { echo "FATAL: trial $trial: publish failed" | tee -a "$RUNNER_LOG"; exit 1; }
    python3 "$HERE/store_fail/storefail_bench.py" fail --state "$st" --failed "$F" \
        2>&1 | tee -a "$RUNNER_LOG"
    python3 "$HERE/store_fail/storefail_bench.py" lookup --state "$st" --failed "$F" \
        --trial "$trial" --out "$OUT_DIR/storefail.csv" 2>&1 | tee -a "$RUNNER_LOG"
    reset_all
done
echo ">>> store_fail done: $OUT_DIR/storefail.csv" | tee -a "$RUNNER_LOG"
