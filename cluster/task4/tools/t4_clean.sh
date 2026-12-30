#!/bin/bash
# Kill every task4 leftover / orphaned container of THIS user on this node; print what survives.
me=$(id -u)
pat='cluster_app/task4/|Apptainer runtime parent|squashfuse|fuse-overlayfs|redis-server|t4mux_|etcd --name t4e|exp1_dht_host[.]py|net_check[.]py'
pids=$(ps -u "$me" -o pid=,args= | grep -E "$pat" | grep -v -e grep -e t4_clean -e 'ps -u' | awk '{print $1}' | tr '\n' ' ')
[ -n "$pids" ] && kill -9 $pids 2>/dev/null
sleep 4
rm -rf /tmp/swiftbot_t4_* /tmp/t4_etcd_* /tmp/t4mux_$(id -un)_* 2>/dev/null
left=$(ps -u "$me" -o pid=,args= | grep -E "$pat" | grep -v -e grep -e t4_clean -e 'ps -u' | cut -c1-110)
echo "$(hostname -s): killed $(echo $pids | wc -w); mux sockets $(ls /tmp | grep -c t4mux)"
[ -n "$left" ] && echo "  STILL RUNNING:" && echo "$left" | sed 's/^/    /' || echo "  clean"
