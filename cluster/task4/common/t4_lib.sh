#!/bin/bash
# Shell helpers shared by task4/run.sh and task4/store_fail/run_storefail.sh.
# Globals used: HOSTS WORKERS DHT_PIDS STORE_PIDS RUN_LOG_DIR RUNNER_LOG STAMP NH
# T4_N_WORKERS HERE EXP1_DIR DHT_PAT ETCD_PAT and the task4_config.sh knobs.

is_self() {
    local n="$1" f s
    f=$(hostname -f); s=$(hostname -s)
    [[ "$n" == "$f" || "$n" == "$s" || "$n" == "$s."* ]]
}

on_node() {   # on_node <node> <command...>  (this cluster can't ssh to itself)
    local n="$1"; shift
    if is_self "$n"; then bash -c "$*"; return; fi
    local attempt rc
    for attempt in 1 2 3 4; do
        ssh -n -o BatchMode=yes -o ConnectTimeout=10 -o StrictHostKeyChecking=no "$n" "$*"
        rc=$?
        [[ $rc -ne 255 ]] && return $rc
        sleep $((attempt * 5))
    done
    return 255
}

# launch_host <node> <log> <cmd>: background <cmd> on <node> as a tracked ssh
# child (exec, so sshd HUPs it when the job ends); sets LAUNCH_PID.
launch_host() {
    local node="$1" log="$2" cmd="$3"
    if is_self "$node"; then
        $cmd >> "$log" 2>&1 < /dev/null &
    else
        ssh -o BatchMode=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=3 \
            -o ConnectTimeout=10 -o StrictHostKeyChecking=no -n "$node" \
            "source $CONDA_BASE/bin/activate $CONDA_ENV && export PYTHONUNBUFFERED=1 && exec $cmd" \
            >> "$log" 2>&1 < /dev/null &
    fi
    LAUNCH_PID=$!
}

kill_pattern_on() {   # kill_pattern_on <pattern> <nodes...>
    local pat="$1"; shift
    local n
    for n in "$@"; do
        [[ -z "$n" ]] && continue
        on_node "$n" "P='$pat'; pkill -u \$(id -u) -f \"\$P\" 2>/dev/null; \
for i in 1 2 3 4 5 6 7 8 9 10; do pgrep -u \$(id -u) -f \"\$P\" >/dev/null || exit 0; sleep 1; done; \
pkill -9 -u \$(id -u) -f \"\$P\" 2>/dev/null; sleep 1; true" || true
    done
}

kill_dht_hosts() {
    local p
    for p in "${DHT_PIDS[@]:-}"; do [[ -n "$p" ]] && kill "$p" 2>/dev/null || true; done
    DHT_PIDS=()
    kill_pattern_on "$DHT_PAT" "${HOSTS[@]:-}"
}

kill_store() {
    local p
    for p in "${STORE_PIDS[@]:-}"; do [[ -n "$p" ]] && kill "$p" 2>/dev/null || true; done
    STORE_PIDS=()
    kill_pattern_on "$ETCD_PAT" "${WORKERS[@]:-}"
    kill_pattern_on "[r]edis-server .*:$T4_STORE_REDIS_PORT" "${WORKERS[@]:-}"
    local n
    for n in "${WORKERS[@]:-}"; do
        [[ -n "$n" ]] && on_node "$n" "rm -rf /tmp/t4_etcd_${STAMP}_*; true" || true
    done
}

# wait_logs <marker> <pids-array-name> <nodes> <logs> <cmds>: every log shows
# <marker>; a host whose ssh died first is relaunched (up to 4x).
wait_logs() {
    local marker="$1"
    local -n _pids="$2" _nodes="$3" _logs="$4" _cmds="$5"
    local -a tries=()
    local t h pending n=${#_nodes[@]}
    for ((h = 0; h < n; h++)); do tries[$h]=0; done
    for t in $(seq 1 120); do
        pending=0
        for ((h = 0; h < n; h++)); do
            grep -q "$marker" "${_logs[$h]}" 2>/dev/null && continue
            pending=1
            kill -0 "${_pids[$h]}" 2>/dev/null && continue
            if (( tries[h] >= 4 )); then
                echo "!!! ${_nodes[$h]} failed to start; last log lines:" | tee -a "$RUNNER_LOG"
                tail -3 "${_logs[$h]}" | sed 's/^/    /' | tee -a "$RUNNER_LOG"
                return 1
            fi
            tries[$h]=$((tries[h] + 1))
            sleep $((tries[h] * 5))
            launch_host "${_nodes[$h]}" "${_logs[$h]}" "${_cmds[$h]}"
            _pids[$h]=$LAUNCH_PID
        done
        [[ $pending -eq 0 ]] && return 0
        sleep 1
    done
    echo "!!! not started within 120s (marker '$marker')" | tee -a "$RUNNER_LOG"
    return 1
}

dht_alive() {
    local h
    [[ ${#DHT_PIDS[@]} -eq $T4_N_WORKERS ]] || return 1
    for ((h = 0; h < T4_N_WORKERS; h++)); do kill -0 "${DHT_PIDS[$h]}" 2>/dev/null || return 1; done
}

start_dht() {   # EXP1_DHT_NODES_PER_HOST peers on every WORKER (never the coordinator)
    local m="$EXP1_DHT_NODES_PER_HOST" h
    local py="$EXP1_DIR/exp1_dht_host.py" k="$EXP1_DHT_KSIZE" al="$EXP1_DHT_ALPHA"
    if [[ "${T4_DHT_DIVERSE:-0}" == 1 ]]; then    # dht_warm: 3 copies on 3 machines,
        py="$HERE/dht_diverse/exp1_dht_host.py" k=12 al=12    # search width 12
    fi
    local -a nodes=() logs=() cmds=()
    DHT_PIDS=()
    for ((h = 0; h < T4_N_WORKERS; h++)); do
        nodes[$h]="${WORKERS[$h]}"
        logs[$h]="$RUN_LOG_DIR/dht_w${h}.log"
        cmds[$h]="python3 -u $py --host-index $h --n-local $m \
--id-offset $((h * m)) --base-port $EXP1_DHT_BASE_PORT --ctrl-port $EXP1_CTRL_PORT \
--bootstrap-host ${WORKERS[0]} --bootstrap-port $EXP1_DHT_BASE_PORT \
--ksize $k --alpha $al --rpc-timeout $EXP1_DHT_RPC_TIMEOUT \
--max-lifetime $EXP1_MAX_LIFETIME"
        : > "${logs[$h]}"
        launch_host "${nodes[$h]}" "${logs[$h]}" "${cmds[$h]}"
        DHT_PIDS[$h]=$LAUNCH_PID
    done
    wait_logs "control port" DHT_PIDS nodes logs cmds || return 1
    local hosts="" w
    for w in "${WORKERS[@]}"; do hosts="${hosts:+$hosts,}$w:$EXP1_CTRL_PORT"; done
    export T4_DHT_HOSTS="$hosts"
}

start_store() {
    local i n eps=""
    STORE_PIDS=()
    if [[ "$T4_STORE_BACKEND" == etcd ]]; then
        if ! on_node "${WORKERS[0]}" "test -x $T4_ETCD_BIN"; then
            echo "FATAL: etcd binary not found at $T4_ETCD_BIN (see task4/README.md)" \
                | tee -a "$RUNNER_LOG"; return 1
        fi
        local cluster=""
        for ((i = 0; i < T4_ETCD_MEMBERS; i++)); do
            cluster="${cluster:+$cluster,}t4e$i=http://${WORKERS[$i]}:$T4_ETCD_PEER_PORT"
        done
        for ((i = 0; i < T4_ETCD_MEMBERS; i++)); do
            n="${WORKERS[$i]}"
            launch_host "$n" "$RUN_LOG_DIR/etcd_$i.log" "$T4_ETCD_BIN --name t4e$i \
--data-dir /tmp/t4_etcd_${STAMP}_$i \
--listen-client-urls http://0.0.0.0:$T4_ETCD_CLIENT_PORT --advertise-client-urls http://$n:$T4_ETCD_CLIENT_PORT \
--listen-peer-urls http://0.0.0.0:$T4_ETCD_PEER_PORT --initial-advertise-peer-urls http://$n:$T4_ETCD_PEER_PORT \
--initial-cluster $cluster --initial-cluster-state new --initial-cluster-token t4-$STAMP"
            STORE_PIDS+=("$LAUNCH_PID")
            eps="${eps:+$eps,}$n:$T4_ETCD_CLIENT_PORT"
        done
    else
        launch_host "${WORKERS[0]}" "$RUN_LOG_DIR/store_redis_0.log" "redis-server --bind 0.0.0.0 \
--port $T4_STORE_REDIS_PORT --protected-mode no --save '' --appendonly no"
        STORE_PIDS+=("$LAUNCH_PID")
        launch_host "${WORKERS[1]}" "$RUN_LOG_DIR/store_redis_1.log" "redis-server --bind 0.0.0.0 \
--port $T4_STORE_REDIS_PORT --protected-mode no --save '' --appendonly no \
--replicaof ${WORKERS[0]} $T4_STORE_REDIS_PORT"
        STORE_PIDS+=("$LAUNCH_PID")
        eps="${WORKERS[0]}:$T4_STORE_REDIS_PORT,${WORKERS[1]}:$T4_STORE_REDIS_PORT"
    fi
    export T4_STORE_ENDPOINTS="$eps"
    sleep 3
    if ! python3 "$HERE/store_client.py" --selftest 2>&1 | tee -a "$RUNNER_LOG"; then
        echo "FATAL: Store-RV backend $T4_STORE_BACKEND did not come up" | tee -a "$RUNNER_LOG"
        return 1
    fi
}

store_alive() {
    local p
    [[ ${#STORE_PIDS[@]} -gt 0 ]] || return 1
    for p in "${STORE_PIDS[@]}"; do kill -0 "$p" 2>/dev/null || return 1; done
}


# --------------------------------------------------------------------------- #
# Persistent ssh masters, one per ordered host pair (see task4/t4_ssh.py).      #
# Copies and control commands reuse them (ControlMaster=no on the client side:  #
# a missing master means a direct connection, never a hang).                    #
# --------------------------------------------------------------------------- #
MUX_PATH='/tmp/t4mux_%u_%h_%p'
MUX_OPTS="-o ControlPath=$MUX_PATH -o BatchMode=yes -o StrictHostKeyChecking=no \
-o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=10 \
-o ServerAliveInterval=15 -o ServerAliveCountMax=4"

stop_mux() {
    local a b
    for a in "${HOSTS[@]:-}"; do
        [[ -z "$a" ]] && continue
        local cmd=""
        for b in "${HOSTS[@]}"; do
            [[ "$a" == "$b" ]] && continue
            cmd="$cmd ssh -O exit $MUX_OPTS $b >/dev/null 2>&1;"
        done
        # Stale socket files make the next `ssh -M` silently run WITHOUT a mux
        # (job 70037): always remove them with the masters.
        # Patterns must not match this very command line (it contains the
        # socket path): kill only real masters, build the path from pieces.
        on_node "$a" "$cmd pkill -u \$(id -u) -f 'ControlMaster=[y]es -o ControlPersist' 2>/dev/null; \
p=t4mu; rm -f /tmp/\${p}x_\$(id -un)_*; true" || true
    done
}

start_mux() {   # T4_SSH_MUX=0 skips it
    [[ "${T4_SSH_MUX:-1}" == 1 ]] || { echo ">>> ssh mux disabled" | tee -a "$RUNNER_LOG"; return 0; }
    stop_mux
    local a b cmd out bad=0 need=$(( ${#HOSTS[@]} - 1 ))
    for a in "${HOSTS[@]}"; do
        cmd="ok=0;"
        for b in "${HOSTS[@]}"; do
            [[ "$a" == "$b" ]] && continue
            # up to 3 tries per master (sshd drops some connections in bursts),
            # each checked for up to 3 s before it counts as failed
            cmd="$cmd up=0; for t in 1 2 3; do \
ssh -O check $MUX_OPTS $b >/dev/null 2>&1 || ssh -fN -o ControlMaster=yes -o ControlPersist=3h $MUX_OPTS $b </dev/null >/dev/null 2>&1; \
for w in 1 2 3 4 5 6; do sleep 0.5; ssh -O check $MUX_OPTS $b >/dev/null 2>&1 && { up=1; break; }; done; \
[ \$up = 1 ] && break; done; ok=\$((ok+up));"
        done
        # count masters that ANSWER, not processes
        cmd="$cmd echo \"  ssh mux \$(hostname -s): \$ok/$(( ${#HOSTS[@]} - 1 )) masters answering\""
        out=$(on_node "$a" "$cmd" 2>&1 | tail -1)
        echo "$out" | tee -a "$RUNNER_LOG"
        [[ "$out" == *" $need/$need masters answering" ]] || bad=1
    done
    return $bad
}

# --------------------------------------------------------------------------- #
clean_containers() {
    local label="$1" n out
    local pat='cluster_app/task4/task4_(worker|flower_server)[.]py|Apptainer runtime parent|squashfuse|fuse-overlayfs'
    for n in "${HOSTS[@]:-}"; do
        [[ -z "$n" ]] && continue
        out=$(on_node "$n" "me=\$(id -u); P='$pat'; \
pids=\$(ps -u \$me -o pid=,args= | grep -E \"\$P\" | grep -v -e grep -e 'ps -u' | awk '{print \$1}' | tr '\n' ' '); \
[ -n \"\$pids\" ] && kill -9 \$pids 2>/dev/null; sleep 2; \
left=\$(ps -u \$me -o args= | grep -E \"\$P\" | grep -v -e grep -e 'ps -u' | wc -l); \
echo \"\$(hostname -s): killed \$(echo \$pids | wc -w), left \$left\"" 2>&1 | tail -1)
        echo "  [clean $label] $out" | tee -a "$RUNNER_LOG"
    done
}

# --------------------------------------------------------------------------- #
# preclean_nodes: at job start, kill every leftover of ours on this job's nodes  #
# (orphans of cancelled jobs, old containers). Nodes are allocated               #
# job-exclusive, and a cancelled job gets ~2 s before SIGKILL, so its own trap   #
# cannot be relied on. Refuses to start if anything survives.                    #
# --------------------------------------------------------------------------- #
preclean_nodes() {
    local n out bad=0
    for n in $(sort -u "${PBS_NODEFILE:-/dev/null}" 2>/dev/null); do
        out=$(on_node "$n" "bash $TASK4_ROOT/tools/t4_clean.sh" 2>&1)
        echo "$out" | sed 's/^/  [preclean] /' | tee -a "$RUNNER_LOG"
        [[ "$out" == *"STILL RUNNING"* ]] && bad=1
    done
    return $bad
}
