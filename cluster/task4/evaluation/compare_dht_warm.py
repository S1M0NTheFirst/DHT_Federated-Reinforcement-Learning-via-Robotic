"""Compare dht_warm with every method, all seeds. Run in cluster/task4:
python evaluation/compare_dht_warm.py random rvfail failpoint alive"""
import csv,glob,statistics as s,sys
from math import comb
F=lambda x:float(x) if x not in('',None) else 0
C='dht_warm store_rv tcp_scp app_cold app_warm periodic dht_periodic cold_restart'.split()
def ev(st,c,sd,f='migration_events.csv'):
    g=glob.glob(f'results/{st}/{c}/seed{sd}/*/{f}')
    if len(g)!=1: return None
    return list(csv.DictReader(open(g[0])))
def gb(st,c,sd):
    r=ev(st,c,sd); t=0
    if c in('store_rv','dht_periodic'): t+=sum(F(x['checkpoint_size_mb'])*int(F(x['replicas_placed'])) for x in r)/1024
    if c=='app_warm': t+=sum(F(x['precopy_mb_sent']) for x in r)/1024
    if c in('periodic','dht_periodic'): t+=sum(F(x['bytes_received']) for x in ev(st,c,sd,'periodic_copies.csv'))/2**30
    if c=='dht_warm': t+=sum(F(x['early_mb'])+F(x['delta_mb']) for x in r)/1024
    return t
def ret(st,c,sd):
    t=ev(st,c,sd,'task_logs.csv')
    if not t: return float('nan')
    v=[F(x['eval_return']) for x in t if int(F(x['fl_round']))>140 and x['eval_return'] not in('',None)]
    return s.mean(v) if v else float('nan')
H=lambda x:(F(x['downtime_ms'])-F(x['transfer_to_restore_ms'])+F(x['policy_load_ms']))/1e3
for st in sys.argv[1:]:
    print('\n##',st)
    for c in C:
        sd=[i for i in(0,1,2) if ev(st,c,i)]; 
        if not sd: continue
        E=[ev(st,c,i) for i in sd]; R=sum(E,[]); ex=[sum(x['state_exact']=='1' for x in e) for e in E]
        same=all(x['crash_delay_s']==y['crash_delay_s'] for i,e in zip(sd,E) for k,x in {(x['robot_id'],x['migration_index']):x for x in e}.items() for y in [ {(y['robot_id'],y['migration_index']):y for y in ev(st,'dht_warm',i) or []}.get(k,x)])
        b=g=0
        for i,e in zip(sd,E):
            w={(y['robot_id'],y['migration_index']):y['state_exact'] for y in ev(st,'dht_warm',i) or []}
            for x in e:
                a=w.get((x['robot_id'],x['migration_index']))
                b+=a=='1' and x['state_exact']!='1'; g+=a is not None and a!='1' and x['state_exact']=='1'
        n=b+g; p=min(1,2*sum(comb(n,i) for i in range(min(b,g)+1))/2**n) if n else 1
        rv=[x for x in R if x.get('rv_down')=='1']
        print(f"{c:13} n{len(R)} exact {ex} {100*sum(ex)/len(R):.1f}% cold {sum(x['restored']!='1' for x in R)} older {sum(x['restored_stale']=='1' for x in R)} p={p:.1e} same={same} killok {sum(x['kill_ok']=='1' for x in R)} | copies GB {s.mean(gb(st,c,i) for i in sd):.2f} | handoff {s.median(map(H,R)):.2f} mean {s.mean(map(H,R)):.2f} down {s.median(F(x['downtime_ms']) for x in R)/1e3:.1f} | return {[round(ret(st,c,i)) for i in sd]}"+(f" | after {sum(x['state_exact']=='1' for x in rv)}/{len(rv)}" if rv else ''))
