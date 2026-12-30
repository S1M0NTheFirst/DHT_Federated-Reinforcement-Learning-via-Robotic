"""
Task4 Flower server = task3's Exp1 server (task2 FedAvg + round_timeout +
ghost pruning) plus the P1 (at-most-once) gate as an explicit epoch fence:

  - every client result carries (robot_id, epoch); the controller bumps the
    robot's epoch at every handoff (Redis t4_epoch:<robot> = k+1 when the
    destination of migration k is launched);
  - T4_P1_GATE=1 (default): a fit/evaluate result whose epoch is below the
    robot's current epoch (max of the Redis value and any epoch seen) is
    dropped before aggregation: a late update or a reconnecting source can
    never be counted;
  - T4_P1_GATE=0: everything is aggregated (the ablation);
  - in both modes, every round logs how many robots were represented more than
    once, the weight share of the extra copies, and the L2 distance between
    the duplicate actors (are the two copies really divergent?) to
    <FL_RESULT_DIR>/p1_rounds.csv;
  - a zombie source that announces t4_zombie_exit:<robot> {"epoch": e} has its
    proxy of that epoch dropped at once (no round timeout).

Env (besides Exp1's): T4_P1_GATE (1/0).
"""
import csv
import json
import logging
import os
import sys
import threading
import time

EXP1 = os.environ.get("EXP1_DIR", "/cluster_app/task3/exp1_source_failure")
sys.path.insert(0, EXP1)
import exp1_flower_server as e1          # noqa: E402  (task3, unchanged)

t2, fl = e1.t2, e1.fl
import numpy as np                       # noqa: E402

logger = logging.getLogger("t4_server")
# Set in run(): the runner writes t4_p1_gate to the controller Redis before it
# launches this server (env vars do not survive the ssh launch path when the
# runner is not on the coordinator). T4_P1_GATE env is only a fallback.
GATE = os.environ.get("T4_P1_GATE", "1") == "1"
P1_FIELDS = ["phase", "round", "n_results", "n_robots", "dup_robots", "dropped",
             "dup_weight_share", "dup_l2_mean", "dup_l2_max", "t"]


def _flat(params) -> np.ndarray:
    arrs = fl.common.parameters_to_ndarrays(params)
    return np.concatenate([a.ravel() for a in arrs]) if arrs else np.zeros(0)


class T4FedAvg(e1.Exp1FedAvg):
    def __init__(self, *args, result_dir: str = ".", **kwargs):
        super().__init__(*args, **kwargs)
        self.epoch_of: dict = {}      # proxy cid -> epoch
        self.max_epoch: dict = {}     # robot_id -> highest epoch seen / announced
        self.p1_path = os.path.join(result_dir, "p1_rounds.csv")
        os.makedirs(result_dir, exist_ok=True)
        with open(self.p1_path, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=P1_FIELDS).writeheader()

    # -- epochs ---------------------------------------------------------------
    def current_epoch(self, rid: str) -> int:
        e = self.max_epoch.get(rid, 0)
        try:
            raw = self.r.get(f"t4_epoch:{rid}") if self.r is not None else None
            if raw is not None:
                e = max(e, int(raw))
        except Exception:                 # noqa: BLE001
            pass
        return e

    def note_results(self, results) -> None:
        super().note_results(results)
        with self.lock:
            for proxy, res in results:
                m = getattr(res, "metrics", None) or {}
                rid, ep = m.get("robot_id"), m.get("epoch")
                if rid is None or ep is None:
                    continue
                self.epoch_of[proxy.cid] = int(ep)
                self.max_epoch[str(rid)] = max(self.max_epoch.get(str(rid), 0), int(ep))

    def gate(self, phase: str, server_round: int, results):
        """Log duplicates; with the gate on, drop stale-epoch results."""
        by_robot: dict = {}
        for item in results:
            m = getattr(item[1], "metrics", None) or {}
            by_robot.setdefault(str(m.get("robot_id", item[0].cid)), []).append(item)
        dup = {rid: items for rid, items in by_robot.items() if len(items) > 1}
        total_w = sum(getattr(res, "num_examples", 0) for _, res in results) or 1
        extra_w, l2s = 0, []
        for items in dup.values():
            ws = sorted((getattr(res, "num_examples", 0) for _, res in items), reverse=True)
            extra_w += sum(ws[1:])
            if phase == "fit":
                vecs = [_flat(res.parameters) for _, res in items]
                l2s += [float(np.linalg.norm(vecs[i] - vecs[j]))
                        for i in range(len(vecs)) for j in range(i + 1, len(vecs))]
        kept, dropped = results, 0
        if GATE:
            kept = []
            for rid, items in by_robot.items():
                cur = self.current_epoch(rid)
                for item in items:
                    ep = (getattr(item[1], "metrics", None) or {}).get("epoch")
                    if ep is not None and int(ep) < cur:
                        dropped += 1
                        logger.warning("P1 gate: dropped %s result of %s epoch %s < %s "
                                       "(round %d)", phase, rid, ep, cur, server_round)
                        continue
                    kept.append(item)
        row = {"phase": phase, "round": server_round, "n_results": len(results),
               "n_robots": len(by_robot), "dup_robots": len(dup), "dropped": dropped,
               "dup_weight_share": round(extra_w / total_w, 5),
               "dup_l2_mean": round(float(np.mean(l2s)), 6) if l2s else "",
               "dup_l2_max": round(float(np.max(l2s)), 6) if l2s else "",
               "t": round(time.time(), 3)}
        try:
            with open(self.p1_path, "a", newline="") as f:
                csv.DictWriter(f, fieldnames=P1_FIELDS).writerow(row)
        except OSError as e:
            logger.warning("p1_rounds.csv: %r", e)
        if dup:
            logger.warning("round %d %s: %d robot(s) represented twice (gate %s, dropped %d)",
                           server_round, phase, len(dup), "on" if GATE else "OFF", dropped)
        return kept

    # -- zombie exits -----------------------------------------------------------
    def prune(self, cm) -> int:
        n = super().prune(cm)
        if cm is None or self.r is None:
            return n
        for cid, proxy in list(cm.all().items()):
            with self.lock:
                rid, ep = self.robot_of.get(cid), self.epoch_of.get(cid)
            if rid is None or ep is None:
                continue
            try:
                raw = self.r.get(f"t4_zombie_exit:{rid}")
            except Exception:             # noqa: BLE001
                return n
            if not raw or int(json.loads(raw).get("epoch", -1)) != ep:
                continue
            logger.warning("dropping zombie proxy %s (%s epoch %d exited)", cid, rid, ep)
            bridge = getattr(proxy, "bridge", None)
            if bridge is not None:
                try:
                    bridge.close()
                except Exception:         # noqa: BLE001
                    pass
            cm.unregister(proxy)
            with self.lock:
                self.robot_of.pop(cid, None)
                self.last_seen.pop(cid, None)
                self.epoch_of.pop(cid, None)
            n += 1
        return n

    def aggregate_fit(self, server_round, results, failures):
        self.note_results(results)
        return super().aggregate_fit(server_round, self.gate("fit", server_round, results),
                                     failures)

    def aggregate_evaluate(self, server_round, results, failures):
        self.note_results(results)
        return super().aggregate_evaluate(
            server_round, self.gate("evaluate", server_round, results), failures)


def run():
    import redis
    global GATE
    rc = redis.Redis(host=t2.REDIS_HOST, port=t2.REDIS_PORT, decode_responses=True)
    raw = rc.get("t4_p1_gate")
    if raw is not None:
        GATE = raw == "1"
    else:
        logger.warning("t4_p1_gate not in Redis; using env T4_P1_GATE (gate %s)",
                       "on" if GATE else "off")
    params = fl.common.ndarrays_to_parameters(t2._initial_actor_arrays())

    def config_fn(server_round: int):
        t2.round_start_time = time.time()
        net = t2.psutil.net_io_counters()
        t2.round_start_net = net.bytes_sent + net.bytes_recv
        return {"round": server_round}

    strategy = T4FedAvg(
        fraction_fit=1.0, fraction_evaluate=1.0,
        min_fit_clients=t2.N_CLIENTS, min_evaluate_clients=t2.N_CLIENTS,
        min_available_clients=t2.N_CLIENTS,
        initial_parameters=params,
        evaluate_metrics_aggregation_fn=t2.weighted_average,
        fit_metrics_aggregation_fn=t2.weighted_average,
        on_fit_config_fn=config_fn, on_evaluate_config_fn=config_fn,
        redis_client=redis.Redis(host=t2.REDIS_HOST, port=t2.REDIS_PORT,
                                 decode_responses=True),
        result_dir=t2.RESULT_DIR,
    )
    threading.Thread(target=strategy.watch, daemon=True).start()
    logger.info("Task4 server: %d clients x %d rounds, round_timeout=%s, P1 gate %s",
                t2.N_CLIENTS, t2.N_ROUNDS, e1.ROUND_TIMEOUT, "ON" if GATE else "OFF")
    hist = fl.server.start_server(
        server_address=t2.SERVER_ADDRESS,
        config=fl.server.ServerConfig(num_rounds=t2.N_ROUNDS, round_timeout=e1.ROUND_TIMEOUT),
        strategy=strategy,
    )
    logger.info("ghost clients dropped: %d", strategy.dropped)
    return hist


def main():
    os.makedirs(t2.RESULT_DIR, exist_ok=True)
    time.sleep(15)
    try:
        t2.save_results(run())
    finally:
        t2.persist_task_logs()
        logger.info("Server shutdown complete")


if __name__ == "__main__":
    main()
