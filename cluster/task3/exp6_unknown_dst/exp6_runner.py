"""
Exp6 runner (host side, on the server node): Exp5 (random source crash, same
delay in every condition) on 4 nodes, with the destination drawn at migration
time among the 2 robot nodes the robot is not on (exp6_logic.plan). App-CR
warm pre-copies one round ahead to a guessed node; a pre-copy on the wrong node
is not used. Everything cluster-facing is Exp1's runner and the migration is
exp5_logic.run_migration, both imported unchanged.

Env (from run.sh): as Exp5, plus CLIENT_NODE_3, EXP6_CRASH_WINDOW,
EXP6_CRASH_SEED (crash delays; 5 = Exp5's delays) and EXP6_SEED (destinations
and guesses).
"""
from __future__ import annotations

import json
import logging
import os
import shlex
import sys
import threading
import time

import redis

HERE = os.path.dirname(os.path.abspath(__file__))
TASK3 = os.path.dirname(HERE)
EXP1 = os.path.join(TASK3, "exp1_source_failure")
EXP5 = os.path.join(TASK3, "exp5_random_crash")
for p in (EXP1, EXP5, HERE):
    sys.path.insert(0, p)

from runner import (                                    # noqa: E402  Exp1 runner
    ClusterConfig, ClusterOps, DHTClient, PreCopies, _SSH_COPY,
    apptainer_instance_name, close_all_ssh_masters_fast, current_node,
    install_signal_handlers, live_status_loop, run_copy, snapshot_task_logs,
    start_fleet, terminate_all_tracked, update_node, warm_up, launch_exp1_flower,
)
from exp1_logic import CONDITIONS, CHECKPOINT_MODE, Event, fill_recovery  # noqa: E402
from exp5_logic import crash_delay, run_migration                          # noqa: E402
from exp6_logic import Exp6EventWriter, plan                               # noqa: E402

LOG = logging.getLogger("exp6_runner")


class Exp6Config(ClusterConfig):
    """Three robot nodes; there is no single "other node" any more."""

    def __init__(self) -> None:
        super().__init__()
        self.client_nodes.append(os.environ["CLIENT_NODE_3"])

    def other_node(self, node: str) -> str:
        raise RuntimeError("Exp6 has no fixed destination: use the migration plan")


class GuessPreCopies(PreCopies):
    """Exp1's app_warm pre-copy, sent to the guessed destination of the robot's
    next migration instead of the only other node. result() already returns
    None when the pre-copy is not on the real destination."""

    def __init__(self, cfg, wait_s: float, guess_of):
        super().__init__(cfg, wait_s)
        self.guess_of = guess_of            # robot id -> guessed node

    def start(self, info: dict) -> None:
        rid = info["robot_id"]
        cid = int(rid.split("_")[1])
        src = current_node(rid)
        dst = self.guess_of(rid)
        d = f"{self.cfg.checkpoint_base}/{apptainer_instance_name(cid)}/{rid}.pre"
        st = {"for_round": int(info.get("for_round", -1)),
              "round": int(info.get("round", -1)), "dst": dst, "dir": d,
              "replay_entries": int(info.get("replay_entries", -1)),
              "ok": False, "ms": 0.0, "bytes": 0, "done": threading.Event()}
        with self.lock:
            self.state[rid] = st

        def work() -> None:
            t = time.perf_counter()
            q = shlex.quote(d)
            cmd = (f"rm -rf {q} && mkdir -p {q} && rsync -a --timeout=30 -e "
                   f"'{_SSH_COPY}' {src}:{q}/ {q}/ && du -sb {q} | cut -f1")
            rr = run_copy(dst, cid, cmd, f"{rid} pre-copy -> {dst.split('.')[0]}")
            st["ms"] = (time.perf_counter() - t) * 1000
            if rr.returncode == 0:
                st["ok"] = True
                try:
                    st["bytes"] = int((rr.stdout or "0").strip().splitlines()[-1])
                except (ValueError, IndexError):
                    pass
            LOG.info("[%s] pre-copy of round %s -> %s (guess): ok=%s %.1fs", rid,
                     st["round"], dst.split(".")[0], st["ok"], st["ms"] / 1000)
            st["done"].set()

        threading.Thread(target=work, daemon=True).start()


def main() -> int:
    install_signal_handlers()
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout)])
    cond = os.environ["EXP1_CONDITION"]
    spec = CONDITIONS[cond]
    tag = os.environ["CONDITION"]                    # exp6_<cond>, unique per condition
    n_rep = int(os.environ.get("EXP1_REPLICAS", "1")) if spec.replicas else 0
    excl = os.environ.get("EXP1_REPLICA_EXCLUDE_DST", "1") == "1"
    probe_timeout = float(os.environ.get("EXP1_PROBE_TIMEOUT", "300"))
    window = float(os.environ.get("EXP6_CRASH_WINDOW", "5.0"))
    crash_seed = int(os.environ.get("EXP6_CRASH_SEED", "5"))
    seed = int(os.environ.get("EXP6_SEED", "6"))

    cfg = Exp6Config()
    nodes = [cfg.server_node, *cfg.client_nodes]
    n_mig = len([x for x in os.environ.get("MIGRATION_ROUNDS", "").split(",") if x.strip()])
    delays = {f"robot_{cid:03d}:m{k}": crash_delay(crash_seed, cid, k, window)
              for cid in range(cfg.num_clients) for k in range(n_mig)}
    plans = {f"robot_{cid:03d}": plan(seed, cid, n_mig, cfg.home_node_for_client(cid),
                                      cfg.client_nodes)
             for cid in range(cfg.num_clients)}
    n_right = sum(m["dst"] == m["guess"] for p in plans.values() for m in p)
    LOG.info("=" * 78)
    LOG.info("Exp6 %s — server=%s robot nodes=%s robots=%d rounds=%d replicas=%d; "
             "destination drawn at migration time (seed %d; warm's guess right for "
             "%d/%d); source crashes U(0, %.1f s) after its save (seed %d)", cond,
             cfg.server_node, cfg.client_nodes, cfg.num_clients, cfg.total_fl_rounds,
             n_rep, seed, n_right, cfg.num_clients * n_mig, window, crash_seed)
    LOG.info("=" * 78)

    os.makedirs(cfg.results_dir, exist_ok=True)
    with open(os.path.join(cfg.results_dir, "exp6_meta.json"), "w") as f:
        json.dump({"condition": cond, "spec": spec.__dict__, "kill_points": ["random"],
                   "crash_window_s": window, "crash_seed": crash_seed,
                   "crash_delays": delays, "seed": seed, "plans": plans,
                   "replicas": n_rep, "exclude_dst": excl, "nodes": nodes,
                   "num_clients": cfg.num_clients, "rounds": cfg.total_fl_rounds,
                   "migration_rounds": os.environ.get("MIGRATION_ROUNDS"),
                   "steps_per_round": os.environ.get("STEPS_PER_ROUND"),
                   "dht_nodes_per_host": os.environ.get("EXP1_DHT_NODES_PER_HOST"),
                   "dht_ksize": os.environ.get("EXP1_DHT_KSIZE"),
                   "precopy_rounds": (os.environ.get("EXP1_PRECOPY_ROUNDS", "1")
                                      if spec.precopy else 0),
                   "started": time.time()}, f, indent=1)

    r = redis.Redis(host=cfg.redis_host, port=cfg.redis_port, decode_responses=True)
    r.flushall()
    writer = Exp6EventWriter(cond, cfg.results_dir)

    dht = None
    if spec.dht:
        dht = DHTClient(os.environ["EXP1_DHT_HOSTS"])
        dht.wait_ready()
        k = int(os.environ.get("EXP1_DHT_KSIZE", "3"))
        dht.refresh(min(k, len(nodes) * int(os.environ.get("EXP1_DHT_NODES_PER_HOST",
                                                           "6")) - 1))

    if os.environ.get("EXP1_WARMUP", "1") == "1":
        warm_up(cfg, nodes)
    flower = launch_exp1_flower(cfg)
    time.sleep(15)
    failed_start = start_fleet(
        cfg, tag, r,
        robot_timeout=float(os.environ.get("EXP1_ROBOT_START_TIMEOUT", "300")),
        overall_timeout=float(os.environ.get("EXP1_FLEET_START_TIMEOUT", "600")))

    mig_count: dict[str, int] = {}
    inflight: set[str] = set()
    lock = threading.Lock()

    def step(rid: str, k: int) -> dict:
        p = plans[rid]
        return p[k] if k < len(p) else p[-1]

    def next_guess(rid: str) -> str:
        with lock:
            k = mig_count.get(rid, 0)
        return step(rid, k)["guess"]

    precopies = GuessPreCopies(cfg, float(os.environ.get("EXP1_PRECOPY_WAIT", "30")),
                               next_guess)

    def handle(rid: str, info: dict, concurrency: int) -> None:
        cid = int(rid.split("_")[1])
        with lock:
            k = mig_count.get(rid, 0)
            mig_count[rid] = k + 1
        src = current_node(rid)
        st = step(rid, k)
        if src != st["src"]:
            LOG.warning("[%s] is on %s, the plan said %s", rid, src, st["src"])
        dst = st["dst"] if st["dst"] != src else next(n for n in cfg.client_nodes
                                                     if n != src)
        bundle = f"{cfg.checkpoint_base}/{apptainer_instance_name(cid)}/{rid}"
        delay = delays.get(f"{rid}:m{k}", crash_delay(crash_seed, cid, k, window))
        ev = Event(robot_id=rid, cid=cid, migration_index=k, src=src, dst=dst,
                   nodes=nodes, kill_point="random",
                   src_bundle=bundle, dst_bundle=bundle,
                   replica_dir=lambda n: f"{cfg.checkpoint_base}/replicas/{rid}",
                   n_replicas=n_rep, exclude_dst=excl, ns=tag,
                   fl_round=int(info.get("fl_round", 0)),
                   replay_entries_pre=int(info.get("replay_entries", -1)))
        ops = ClusterOps(cfg, r, dht, ev, tag, probe_timeout, info.get("files"),
                         precopies if spec.precopy else None)
        LOG.info("[%s] migration #%d round %s %s -> %s (drawn now); source crashes "
                 "+%.2fs after save", rid, k, info.get("fl_round"), src, dst, delay)
        try:
            m = run_migration(ev, spec, ops, delay)
        except Exception as e:                           # noqa: BLE001
            import traceback
            LOG.error("[%s] migration failed in runner: %r\n%s", rid, e,
                      traceback.format_exc())
            # The robot must come back somewhere or FedAvg (min_fit_clients =
            # all robots) stalls: make sure the source is gone, start cold.
            m = {"robot_id": rid, "src_node": src, "dst_node": dst,
                 "kill_point": "random", "migration_index": k, "crash_delay_s": delay,
                 "restore_error": f"runner exception: {e!r}"[:200]}
            try:
                ops.kill_source()
                ops.kill_dst()          # never two copies of one robot
                ops.clear_dir(dst, bundle)
                ops.launch(False)
                m["robot_back"] = int(ops.wait_probe() is not None)
            except Exception as e2:                      # noqa: BLE001
                LOG.error("[%s] cold fallback failed too: %r", rid, e2)
        update_node(rid, dst)
        if spec.precopy:
            with precopies.lock:
                pst = precopies.state.get(rid)
            if pst is not None and pst["for_round"] == int(info.get("fl_round", 0)):
                pst["done"].wait(30)
                m["dst_guess"] = pst["dst"]
                m["guess_right"] = int(pst["dst"] == dst)
                m["precopy_mb_sent"] = round(float(pst.get("bytes", 0)) / (1024 * 1024), 3)
                if pst["dst"] != dst:            # the unused pre-copy on the wrong node
                    ops.clear_dir(pst["dst"], bundle + ".pre")
        m.update(fl_round=int(info.get("fl_round", 0)),
                 checkpoint_mode=CHECKPOINT_MODE[cond], concurrency_level=concurrency,
                 success_rate_pre=float(info.get("success_rate", 0)),
                 eval_return_pre=float(info.get("eval_return_pre", 0)),
                 success_rate_post="", regression_pct="", fl_rounds_to_recover="")
        writer.write_event(m)
        LOG.info("[%s] done: crash %s (%s) restored=%s stale=%s served_by=%s%s "
                 "downtime=%.1fs", rid,
                 "IN FLIGHT" if m.get("crash_in_flight") else "after the migration",
                 m.get("crash_phase"), m.get("restored"), m.get("restored_stale"),
                 m.get("served_by"),
                 (f" guess={'right' if m.get('guess_right') else 'wrong'}"
                  if "guess_right" in m else ""),
                 float(m.get("downtime_ms", 0) or 0) / 1000)

    def run_handle(rid, info, n):
        try:
            handle(rid, info, n)
        finally:
            with lock:
                inflight.discard(rid)

    def monitor() -> None:
        LOG.info("[Monitor] watching migration requests (concurrent)")
        while True:
            try:
                for key in r.keys("migration_request:robot_*"):
                    raw = r.get(key)
                    if not raw:
                        continue
                    info = json.loads(raw)
                    rid = info["robot_id"]
                    with lock:
                        if rid in inflight:
                            continue
                        inflight.add(rid)
                        n = len(inflight)
                    r.delete(key)
                    threading.Thread(target=run_handle, args=(rid, info, n),
                                     daemon=True).start()
                if spec.precopy:
                    for key in r.keys("exp1_precopy:robot_*"):
                        raw = r.get(key)
                        r.delete(key)
                        if raw:
                            precopies.start(json.loads(raw))
            except Exception as e:                       # noqa: BLE001
                LOG.error("[Monitor] %r", e)
            time.sleep(0.5)

    threading.Thread(target=monitor, daemon=True).start()
    threading.Thread(target=live_status_loop, args=(cfg, r, writer, 30),
                     daemon=True).start()

    # Same stop rules as Exp1/Exp5: all robots done, Flower exited, no first
    # round in time, or no new eval row for EXP1_STALL_TIMEOUT s.
    stall_s = float(os.environ.get("EXP1_STALL_TIMEOUT", "1800"))
    first_s = float(os.environ.get("EXP1_FIRST_ROUND_TIMEOUT", "600"))
    partial = os.path.join(cfg.results_dir, "task_logs.partial.csv")
    n_last, t_change, t_snap, stalled = 0, time.time(), 0.0, False
    try:
        if failed_start:
            LOG.error("FATAL [Launch] %d robot(s) never started (%s): FedAvg would wait "
                      "for them forever. Stopping.", len(failed_start),
                      ",".join(failed_start))
            stalled = True
        t_fleet = time.time()
        while not stalled:
            done = sum(1 for cid in range(cfg.num_clients)
                       if r.get(f"robot_done:robot_{cid:03d}"))
            if done >= cfg.num_clients:
                LOG.info("[Wait] all robots done.")
                break
            if flower.poll() is not None:
                LOG.info("[Wait] Flower exited rc=%s — FL complete.", flower.returncode)
                time.sleep(10)
                break
            n = r.llen("task_logs")
            if n == 0:
                if time.time() - t_fleet > first_s:
                    LOG.error("FATAL [Start] no FL round finished within %.0fs of the "
                              "fleet starting. Stopping.", first_s)
                    stalled = True
                    break
            elif n != n_last:
                if n_last == 0:
                    LOG.info("[Start] first FL round finished %.0fs after the fleet "
                             "started", time.time() - t_fleet)
                n_last, t_change = n, time.time()
            elif time.time() - t_change > stall_s:
                LOG.error("[Wait] FL STALLED: no new eval results for %.0fs. Stopping; "
                          "finished results are kept.", stall_s)
                stalled = True
                break
            if time.time() - t_snap > 60:
                snapshot_task_logs(r, partial)
                t_snap = time.time()
            time.sleep(15)
    finally:
        snapshot_task_logs(r, partial)
        terminate_all_tracked(hard_after=5.0)
        time.sleep(2)
        close_all_ssh_masters_fast()
        try:
            rows = []
            for x in r.lrange("task_logs", 0, -1):
                try:
                    rows.append(json.loads(x))
                except ValueError:
                    continue
            LOG.info("recovery columns filled for %d events",
                     fill_recovery(writer.path, rows))
        except Exception as e:                           # noqa: BLE001
            LOG.warning("could not fill recovery columns: %r", e)
    LOG.info("Migration events: %d -> %s", writer.event_count, writer.path)
    return 1 if stalled else 0


if __name__ == "__main__":
    sys.exit(main())
