# task4 — ICDCS re-run campaign (new testbed)

One campaign that re-runs every main experiment of the IPDPS submission on a new
testbed and adds the baselines the IPDPS reviewers asked for. task2 and task3
code and results are left untouched: task4 imports task3's runner, worker, DHT
host and Flower server, and points three runner globals at the task4 files.

## Testbed (E1)

- 1 coordinator: Flower FedAvg, controller Redis, migration runner.
- `T4_N_WORKERS` workers (default 4), with 20 robots (5 per worker).
- Bundle replicas: r = `T4_REPLICAS` = 2, on workers only. They are never on
  the source, the destination or the coordinator.
- Destination: drawn at migration time among the other workers
  (`task4_logic.plan`). App-CR warm must guess it one round ahead.
- DHT ring: on the workers only (6 peers per worker, k = 3), using UDP ports
  23300–23305, inside the admin's 23000–24000 range.

## Studies and conditions (`T4_STUDY`, `T4_CONDITION`)

| study | what happens to the source | conditions |
|---|---|---|
| `random` (main) | crashes U(0, 5 s) after its save, with the same delay in every condition | dht_frl, store_rv, periodic, dht_periodic, tcp_scp, app_cold, app_warm, cold_restart |
| `failpoint` | killed after_save / mid_transfer / after_transfer (rotating) | same as random |
| `alive` | no crash: real relocation, source stopped at the end | dht_frl, store_rv, periodic, tcp_scp, app_cold, app_warm |
| `p1` | NOT stopped: keeps training for `T4_ZOMBIE_ROUNDS` = 3 rounds | p1_gate_on, p1_gate_off |
| `precrash` | crash U(0, 18 s) after the START of the last round before the planned migration: usually before the migration starts, often before that round's copy exists | dht_warm, dht_warm2, store_rv, store_warm, periodic, dht_periodic, tcp_scp, app_cold, app_warm, cold_restart |

`precrash` rules (same for every method, `task4_logic.run_crash_before`): a copy counts only if it
was complete at the crash; the destination restores the newest one the method can find (its own
early / periodic / pre-copy, else a copy published at an earlier migration), else it starts cold.
`steps_lost` counts from the last fit the source completed. `dht_warm2` also copies one round
earlier; `store_warm` is Store-RV with the early copy of dht_warm. If the migration starts before
the drawn time, the same clock runs on and the crash hits during it (`crash_before=0`).
Run dht_warm / dht_warm2 and dht_periodic in separate jobs. Tests: `python test_precrash.py`.

What each condition does:

- **dht_frl**: save, copy to r = 2 workers, publish the record in Kademlia. The
  destination resolves the record and pulls from any copy.
- **store_rv** (E2): the same protocol, but records go in a 3-member etcd on
  workers 0–2 (`T4_STORE_BACKEND=redis` uses a Redis primary plus replica
  instead).
- **periodic** (E3):
  - Every `T4_PERIODIC_EVERY` rounds, the robot writes its bundle after fit and
    the runner rsyncs it, incrementally, to r = 2 workers.
  - At migration time, the destination pulls the fresh bundle from the source.
    If the source has died, it restores the newest periodic copy.
- **dht_periodic** (E3): DHT-FRL, plus the periodic copy as a fallback. This
  covers the window before publication.
- **tcp_scp**: App-CR direct (scp from the source).
- **app_cold**: rsync from the source. It is dropped from the main runs because
  it nearly coincides with direct.
- **app_warm**: pre-copy to the guessed destination one round ahead.
- **cold_restart**: no state is carried; the robot starts cold.
- **p1_gate_on / p1_gate_off** (E6):
  - Both use the DHT-FRL handoff with a zombie source.
  - The task4 Flower server fences on an epoch: the controller bumps
    `t4_epoch:<robot>` at every handoff, and with the gate on, results with an
    older epoch are dropped.
  - Every round is logged to `p1_rounds.csv`: robots seen twice, the weight
    share of the extra copies, and the L2 distance between duplicate actors.

### Note on Periodic

The learner's un-federated state changes only during fit. A periodic copy taken
right after the last fit therefore holds the same train_step and replay buffer
as the migration bundle, and the actor is replaced by FedAvg at the next round
anyway. `state_exact` counts this case as exact, and `restored_stale` records
that the copy came from a periodic copy.

Expect Periodic with `T4_PERIODIC_EVERY=1` to restore about as well as DHT-FRL.
The difference is its steady-state cost: copying every robot every round. That
cost is in `periodic_copies.csv` (bytes received and robot-side save time per
copy). To trade cost for staleness, run it again with `T4_PERIODIC_EVERY=5`.

## Other experiments

| id | what | where |
|---|---|---|
| E4 | 3 seeds (`T4_SEED=0+1+2`; seed 0 reuses task3's crash delays, paths differ because there are 4 workers) with 95% CIs | `evaluation/summarize.py` |
| E5 | cross-GPU bundle restore, all ordered pairs of P100 / RTX 3090 / RTX 4080 | `gpu_portability/bundle_xgpu.py` |
| E7 | measured bundle recovery under host failures (DHT vs etcd vs central), every failure set of up to 3 of the 5 hosts | `store_fail/run_storefail.sh` |
| E9 | PPO bundle size per component and bit-exact restore | `ppo_bundle/ppo_bundle.py` |

## One-time setup on the cluster

etcd for Store-RV is a static binary installed in `$HOME`, with no root needed:

```bash
mkdir -p ~/opt && cd ~/opt
curl -L https://github.com/etcd-io/etcd/releases/download/v3.5.17/etcd-v3.5.17-linux-amd64.tar.gz | tar xz
mv etcd-v3.5.17-linux-amd64 etcd && ~/opt/etcd/etcd --version
```

## Submitting (on the head node)

Each job needs 5 nodes. Use the known-good ones:
`export WORKING_NODES="n005 n016 n024 n027 n035"`.

```bash
cd ~ && python3 cluster/task4/test_task4_logic.py              # unit tests (fast)

# 1) smoke: every condition of a study, tiny fleet (~10 min each)
NEED=5 cluster/tools/submit_free.sh cluster/task4/run.sh \
  -v T4_STUDY=random,T4_CONDITION=all,OVR_T4_QUICK=1 -l walltime=02:30:00
NEED=5 cluster/tools/submit_free.sh cluster/task4/run.sh \
  -v T4_STUDY=p1,T4_CONDITION=all,OVR_T4_QUICK=1 -l walltime=01:00:00

# 2) scale test: full 20-robot fleet, 12 rounds
NEED=5 cluster/tools/submit_free.sh cluster/task4/run.sh \
  -v T4_STUDY=random,T4_CONDITION=dht_frl+store_rv+periodic,OVR_T4_SCALE_TEST=1 -l walltime=01:30:00

# 3) full runs: one job per condition x seed (~1.5 h each)
NEED=5 cluster/tools/submit_free.sh cluster/task4/run.sh \
  -v T4_STUDY=random,T4_CONDITION=dht_frl,T4_SEED=0 -l walltime=02:00:00
```

Full-run budget (advisor's plan, about 49 runs of about 1.3 h each):

- **random**: dht_frl, store_rv, periodic, dht_periodic, tcp_scp, app_warm,
  cold_restart × seeds 0, 1, 2 = 21 runs.
- **failpoint**: dht_frl, tcp_scp, cold_restart × seeds 0, 1, 2, plus
  store_rv and periodic × seed 0 = 11 runs.
- **alive**: dht_frl, store_rv, tcp_scp, app_warm × seeds 0, 1, 2 = 12 runs.
- **p1**: p1_gate_on × seed 0, plus p1_gate_off × seeds 0, 1, 2 = 4 runs.
- **store_fail**: `NEED=5 cluster/tools/submit_free.sh cluster/task4/store_fail/run_storefail.sh`,
  1 job of about 1 h. For the new design add `-v T4_DHT_DIVERSE=1` (records on
  3 different machines; rows labelled `dht_warm`). List the nodes in ascending
  order: the job must run on the lowest-numbered one, the coordinator.

## Outputs

`results/<study>/<condition>/seed<s>/<jobid>/` contains:

- `migration_events.csv`: one row per migration. Columns are task3 Exp5's plus
  `study`, `seed`, `replica_nodes`, `dst_guess`, `guess_right`,
  `periodic_fetch_ms`, `periodic_round`, `periodic_node`, `train_step_pre`,
  `train_step_post` and `state_exact`.
- `task_logs.csv`: per robot per round evaluation.
- `periodic_copies.csv`: periodic conditions only.
- `p1_rounds.csv`: written by the task4 Flower server in every run.
- `t4_meta.json`: crash delays, paths, replica settings and seeds.

Logs go to `logs/<study>/...`. Summary across seeds:

```bash
python3 cluster/task4/evaluation/summarize.py --results cluster/task4/results
```

## Files

| file | role |
|---|---|
| `task4_logic.py` | state machine for all studies (no cluster I/O), with draws and seeds |
| `test_task4_logic.py` | unit tests with timed fake ops |
| `task4_runner.py` | orchestrator on the coordinator (T4Ops, PeriodicCopies) |
| `task4_worker.py` | robot worker: epoch, train_step, periodic copies, zombie source |
| `task4_flower_server.py` | Exp1 server plus the epoch fence (P1 gate) and the duplicate log |
| `store_client.py` | Store-RV client (etcd v3 JSON gateway, or Redis with a replica) |
| `run.sh`, `common/task4_config.sh`, `common/t4_lib.sh` | job script, knobs, shell helpers |

## Study `rvfail` (rendezvous failure, added 2026-12-21)

Same as `random` (identical crash delays, paths and replica sets), but once the
first wave (20 migrations) is written and no migration is in flight, the
rendezvous services on the first 2 workers are SIGKILLed and stay down: the
DHT peers there (2 of 4 DHT hosts) and the etcd members there (2 of 3, so etcd
loses quorum). The robots on those hosts keep running and still hold replicas.
Conditions: `dht_frl`, `store_rv`. Every rvfail run starts from a fresh ring /
etcd cluster. The DHT client fails over to a live host (`FailoverDHT`), as the
etcd client fails over across endpoints; a call nobody answers is ok=0.
Column `rv_down`: 0 = rendezvous intact, 1 = already down when the migration
started, 2 = killed while it was in flight. `rvfail.json` records when and where.
Knobs: `T4_RVFAIL_AFTER` (default NUM_CLIENTS), `T4_RVFAIL_HOSTS` (2),
`T4_RVFAIL_QUIET_S` (120; 5 in QUICK).

    NEED=5 cluster/tools/submit_free.sh cluster/task4/run.sh \
        -v T4_STUDY=rvfail,T4_CONDITION=all,T4_SEED=0 -l walltime=04:00:00
