#!/bin/bash
# Scan ALL cluster nodes: which can a job use right now? Run on the head node:
#   bash ~/cluster/tools/scan_nodes.sh
D=.cluster.pssclabs.com
SSHO="-o BatchMode=yes -o ConnectTimeout=8 -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR"
BAD="n004 n020 n033 n034"          # gave trouble in earlier jobs
T=$(mktemp -d)
echo "Scanning all nodes (about 1 minute)..."
# 1) every node: name, scheduler state, cores, number of jobs on it
pbsnodes -a | awk '
  /^[^ \t]/ { if (n != "") print n, st, np, nj; n = $1; sub(/\..*/, "", n); st = "?"; np = "?"; nj = 0; next }
  /^[ \t]+state =/ { st = $3 }
  /^[ \t]+np =/    { np = $3 }
  /^[ \t]+jobs =/  { sub(/^[ \t]+jobs = /, ""); m = split($0, a, ","); split("", u); c = 0
                     for (i = 1; i <= m; i++) { j = a[i]; sub(/.*\//, "", j); if (j != "" && !(j in u)) { u[j] = 1; c++ } }
                     nj = c }
  END { if (n != "") print n, st, np, nj }' | sort -V > $T/nodes
# 2) every free node, in parallel: ssh, load, our software, my leftover processes
while read -r n st np nj; do
  [[ "$st" == free ]] || continue
  ( out=$(timeout 45 ssh $SSHO $n$D 'l=$(cut -d" " -f1 /proc/loadavg); c=$(nproc); s=OK
          { source $HOME/miniconda3/bin/activate base && python3 -c "import kademlia, redis" \
            && command -v apptainer && command -v rsync; } >/dev/null 2>&1 || s=MISSING
          m=$(pgrep -u $(id -u) -f "[r]edis-server|[a]pptainer|[e]xp1_|[d]ht_ring|[f]lower_server" | wc -l)
          echo "$l $c $s $m"' 2>/dev/null) || out="SSHFAIL"
    echo "$n $out" > $T/p_$n ) &
done < $T/nodes
wait
# 3) table + candidates
printf "\n%-6s %-16s %-5s %-5s %-8s %-6s %-9s %-9s %s\n" NODE STATE CORES JOBS SSH LOAD SOFTWARE LEFTOVER VERDICT
U=""
while read -r n st np nj; do
  ssh_ok=- load=- sw=- mine=- v=""
  if [[ "$st" != free ]]; then v="not free"
  else
    read -r _ a b c d < $T/p_$n
    if [[ "$a" == SSHFAIL || -z "$a" ]]; then ssh_ok=FAIL; v="ssh failed"
    else
      ssh_ok=OK load=$a sw=$c mine=$d
      if   [[ "$c" != OK ]]; then v="software missing"
      elif [[ "$d" != 0 ]]; then v="YOUR leftover processes"
      elif [[ "$nj" != 0 ]]; then v="shared: other jobs on it"
      elif awk "BEGIN{exit !($a > $b / 4)}"; then v="busy (load > cores/4)"
      elif [[ " $BAD " == *" $n "* ]]; then v="known trouble, avoid"
      else v="CANDIDATE"; U="$U $n"; fi
    fi
  fi
  printf "%-6s %-16s %-5s %-5s %-8s %-6s %-9s %-9s %s\n" "$n" "$st" "$np" "$nj" "$ssh_ok" "$load" "$sw" "$mine" "$v"
done < $T/nodes
# 4) ssh mesh between candidates (each candidate -> every other one), in parallel
echo; echo "ssh mesh between candidates:$U"
for a in $U; do
  ( timeout 300 ssh $SSHO $a$D "for b in $U; do [ \$b = $a ] && continue
      timeout 20 ssh $SSHO \$b$D true && echo \"$a \$b OK\" || echo \"$a \$b FAIL\"; done" > $T/m_$a 2>/dev/null \
    || echo "$a * FAIL" > $T/m_$a ) &
done
wait
cat $T/m_* 2>/dev/null | grep FAIL | sed 's/^/  FAIL: /'
# drop the node in the most failed pairs until the rest all reach each other
cat $T/m_* 2>/dev/null | awk '$3 == "FAIL"' > $T/fails
GOOD="$U"
while [[ -s $T/fails ]]; do
  worst=$(awk '{c[$1]++; if ($2 != "*") c[$2]++} END {for (n in c) print c[n], n}' $T/fails | sort -k1,1nr -k2,2 | head -1 | cut -d" " -f2)
  GOOD=$(for x in $GOOD; do [[ $x != "$worst" ]] && echo -n "$x "; done)
  awk -v w="$worst" '$1 != w && $2 != w' $T/fails > $T/f2; mv $T/f2 $T/fails
  echo "  dropped $worst (cannot reach, or be reached by, the others)"
done
GOOD=" $(echo $GOOD)"
k=$(wc -w <<< "$GOOD")
echo; echo "USABLE NOW ($k nodes):$GOOD"
echo "-> enough for $((k / 3)) job(s) at the same time. Split into groups of 3 (never share a node):"
set -- $GOOD; i=1
while [[ $# -ge 3 ]]; do echo "   job $i: WORKING_NODES=\"$1 $2 $3\""; shift 3; i=$((i + 1)); done
rm -rf $T
