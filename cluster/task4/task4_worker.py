#!/usr/bin/env python3
"""Task4 robot worker = task3's Exp1 worker (task2's online-SAC robot, restore
on start, orphan guard, a migration source that never resumes) plus:

  - epoch: every fit/evaluate result carries (robot_id, epoch). The first
    launch is epoch 0; the relaunch after migration k is epoch k+1
    (T4_EPOCH). The task4 Flower server fences on it (P1 gate).
  - train_step in the migration request and in the restore probe, so the
    runner can check the restored learner state exactly (state_exact).
  - periodic copies (T4_PERIODIC_EVERY = n > 0): after every n-th fit the
    robot writes its bundle to <chk>.per (atomic directory swap) and announces
    it (t4_periodic:<robot>); the runner copies it to r workers.
  - zombie source (T4_ZOMBIE_ROUNDS = G > 0, P1 study): after its migration
    request the source does NOT stop; it keeps training and submitting for G
    more fit rounds, then announces t4_zombie_exit:<robot> and exits.

Env (besides task2's / Exp1's): T4_EPOCH, T4_PERIODIC_EVERY, T4_ZOMBIE_ROUNDS.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import shutil
import socket
import sys
import time

sys.path.insert(0, os.environ.get("TASK2_WORKER_DIR", "/cluster_app/task2/worker"))
sys.path.insert(0, os.environ.get("EXP1_DIR", "/cluster_app/task3/exp1_source_failure"))

from exp1_worker import bundle_files, orphan_guard   # noqa: E402  (task3, unchanged)

EPOCH = int(os.environ.get("T4_EPOCH", "0"))
PERIODIC_EVERY = int(os.environ.get("T4_PERIODIC_EVERY", "0"))
EARLY = int(os.environ.get("T4_EARLY", "0"))
ZOMBIE_ROUNDS = int(os.environ.get("T4_ZOMBIE_ROUNDS", "0"))
PRECRASH = os.environ.get("T4_PRECRASH", "0") == "1"
# precrash: the planned migration this robot was relaunched for (already done)
SKIP_ROUND = int(os.environ.get("T4_SKIP_ROUND", "-1"))


def restore_on_start(robot, r, restore_dir: str, relaunch: bool, action_mse) -> dict | None:
    """task3's restore_on_start + train_step_post. Never raises: a bad bundle
    means a cold start, not a dead robot."""
    if not relaunch:
        return None
    rid = robot.robot_id
    t = time.perf_counter()
    restored, err = 0, ""
    if restore_dir:
        try:
            robot.load_bundle(restore_dir)
            restored = 1
        except Exception as e:                           # noqa: BLE001
            err = repr(e)[:200]
    load_ms = (time.perf_counter() - t) * 1000
    mse = -1.0
    raw = r.get(f"probe_pre:{rid}")
    if raw:
        try:
            mse = float(action_mse(pickle.loads(bytes.fromhex(raw)), robot.probe_actions()))
        except Exception:                                # noqa: BLE001
            pass
    m = {"policy_action_mse": mse, "policy_weight_l2": -1,
         "policy_load_ms": round(load_ms, 2),
         "replay_entries_post": len(robot.replay),
         "train_step_post": int(robot.sac.train_step),
         "restored": restored, "restore_error": err, "epoch": EPOCH}
    r.set(f"probe_metrics:{rid}", json.dumps(m), ex=3600)
    return m


def save_periodic(robot, chk_dir: str, ext: str = ".per") -> tuple[dict, float]:
    """Write the bundle to <chk>.per.new, then swap it in as <chk>.per, so a
    reader only ever sees a complete copy (or none, for an instant)."""
    t = time.perf_counter()
    new, cur = chk_dir + ext + ".new", chk_dir + ext
    shutil.rmtree(new, ignore_errors=True)
    info = robot.save_bundle(new)
    shutil.rmtree(cur, ignore_errors=True)
    os.replace(new, cur)
    return info, (time.perf_counter() - t) * 1000


def t4_client(osw, robot, r, condition: str, grace_s: float, precopy_rounds: int = 0):
    base = osw._make_flower_client(robot, r, condition, False)
    Base = type(base)

    class T4Client(Base):
        zombie_left = None          # rounds a zombie source still trains

        def _maybe_migrate(self, fl_round: int):
            if fl_round not in self.forced_rounds or self.zombie_left is not None:
                return
            rid = self.robot.robot_id
            a_pre = self.robot.probe_actions()
            info = self.robot.save_bundle(self.chk_dir)
            files = bundle_files(self.chk_dir)
            r.set(f"probe_pre:{rid}", pickle.dumps(a_pre).hex(), ex=3600)
            r.set(f"ready_for_criu:{rid}", "1", ex=3600)
            r.set(f"migration_request:{rid}", json.dumps({
                "robot_id": rid, "fl_round": fl_round, "epoch": EPOCH,
                "success_rate": self.robot.last_eval_success,
                "eval_return_pre": self.robot.last_eval_return,
                "task_counter": self.robot.total_env_steps,
                "train_step": int(self.robot.sac.train_step),
                "bundle_mb": info["bundle_mb"], "files": files,
                "replay_entries": info["replay_entries"],
            }), ex=3600)
            if ZOMBIE_ROUNDS > 0:
                self.zombie_left = ZOMBIE_ROUNDS
                osw.logger.warning(f"[{rid}] migration requested at fl_round={fl_round}; "
                                   f"ZOMBIE: keeps training for {ZOMBIE_ROUNDS} rounds")
                return
            osw.logger.info(f"[{rid}] migration requested at fl_round={fl_round} "
                            f"(bundle={info['bundle_mb']:.2f}MB) - source waits to be killed")
            time.sleep(grace_s)
            osw.logger.error(f"[{rid}] source NOT killed within {grace_s:.0f}s - exiting "
                             f"so the robot never runs twice")
            r.set(f"exp1_source_selfexit:{rid}", str(time.time()), ex=86400)
            os._exit(4)

        def _zombie_tick(self) -> None:
            if self.zombie_left is None:
                return
            if self.zombie_left <= 0:
                rid = self.robot.robot_id
                r.set(f"t4_zombie_exit:{rid}", json.dumps({"epoch": EPOCH, "t": time.time()}),
                      ex=86400)
                osw.logger.warning(f"[{rid}] zombie source exits (epoch {EPOCH})")
                time.sleep(1.5)             # let the server's watcher drop this proxy
                os._exit(0)
            self.zombie_left -= 1

        def _progress(self, rd: int, name: str = "t4_progress", **extra) -> None:
            """precrash: the learner state after the last completed fit (round rd)."""
            r.set(f"{name}:{self.robot.robot_id}", json.dumps({
                "robot_id": self.robot.robot_id, "round": rd, "epoch": EPOCH,
                "train_step": int(self.robot.sac.train_step),
                "replay_entries": len(self.robot.replay), "t": time.time(), **extra}), ex=3600)

        def fit(self, params, config):
            self._zombie_tick()
            rd = int(config.get("round", 0))
            rid = self.robot.robot_id
            if PRECRASH:
                self._progress(rd - 1)
                if rd + 1 in self.forced_rounds:        # the crash clock starts here
                    self._progress(rd - 1, "t4_lastround", for_round=rd + 1)
            if precopy_rounds > 0 and rd + precopy_rounds in self.forced_rounds:
                pre_dir = self.chk_dir + ".pre"
                info = self.robot.save_bundle(pre_dir)
                r.set(f"exp1_precopy:{rid}", json.dumps({
                    "robot_id": rid, "round": rd, "for_round": rd + precopy_rounds,
                    "files": bundle_files(pre_dir),
                    "replay_entries": info["replay_entries"], "t": time.time(),
                }), ex=3600)
            arrays, n, metrics = super().fit(params, config)
            if PRECRASH:
                self._progress(rd)
            if (PERIODIC_EVERY > 0 and rd % PERIODIC_EVERY == 0
                    and self.zombie_left is None):
                info, ms = save_periodic(self.robot, self.chk_dir)
                r.set(f"t4_periodic:{rid}", json.dumps({
                    "robot_id": rid, "round": rd, "epoch": EPOCH,
                    "files": bundle_files(self.chk_dir + ".per"),
                    "replay_entries": info["replay_entries"],
                    "train_step": int(self.robot.sac.train_step),
                    "save_ms": round(ms, 2), "t": time.time(),
                }), ex=3600)
            # Early copies. After the last fit before a planned migration the
            # learner state no longer changes until then: ship it now. EARLY=2
            # also ships the fit before that one, so a crash during the last
            # round still finds a copy.
            ahead = next((j for j in range(1, EARLY + 1) if rd + j in self.forced_rounds), 0)
            if ahead and self.zombie_left is None:
                info, ms = save_periodic(self.robot, self.chk_dir, ".early")
                r.set(f"t4_early:{rid}", json.dumps({
                    "robot_id": rid, "round": rd, "for_round": rd + ahead, "epoch": EPOCH,
                    "replay_entries": info["replay_entries"],
                    "train_step": int(self.robot.sac.train_step),
                    "save_ms": round(ms, 2), "t": time.time(),
                }), ex=3600)
            return arrays, n, {**metrics, "robot_id": rid, "epoch": EPOCH}

        def evaluate(self, params, config):
            loss, n, metrics = super().evaluate(params, config)
            return loss, n, {**metrics, "robot_id": self.robot.robot_id, "epoch": EPOCH}

    client = T4Client()
    client.forced_rounds = set(client.forced_rounds) - {SKIP_ROUND}
    return client


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--client-id", type=int, required=True)
    p.add_argument("--num-clients", type=int, default=20)
    p.add_argument("--container-type", type=str, default="cpu_specialist")
    p.add_argument("--run-tag", type=str, default="t4")
    args = p.parse_args()
    orphan_guard(float(os.environ.get("EXP1_MAX_LIFETIME", "21600")))

    import redis
    import flwr as fl
    import online_sac_worker as osw               # task2 worker, unchanged
    from probe import PolicyProbe

    r = redis.Redis(host=os.getenv("REDIS_HOST", "localhost"),
                    port=int(os.getenv("REDIS_PORT", "6379")), decode_responses=True)
    server = os.getenv("MASTER_ADDRESS", "127.0.0.1:8470")
    condition = os.getenv("CONDITION", "t4")
    robot = osw.OnlineSACRobot(args.client_id)
    r.set(f"exp1_pid:{robot.robot_id}", json.dumps({
        "host": socket.gethostname().split(".")[0], "pid": os.getpid(),
        "tag": args.run_tag, "epoch": EPOCH, "t": time.time()}), ex=86400)
    info = restore_on_start(robot, r, os.getenv("RESTORE_DIR", ""),
                            os.getenv("EXP1_RELAUNCH", "0") == "1", PolicyProbe.action_mse)
    osw.logger.info(f"[{robot.robot_id}] task4 worker start tag={args.run_tag} "
                    f"epoch={EPOCH} pid={os.getpid()} relaunch_info={info}")
    client = t4_client(osw, robot, r, condition,
                       float(os.environ.get("EXP1_SOURCE_GRACE", "900")),
                       int(os.environ.get("EXP1_PRECOPY_ROUNDS", "0")))
    retry = 0
    while retry < 10 and not osw.shutdown_requested:
        try:
            fl.client.start_numpy_client(server_address=server, client=client)
            osw.logger.info(f"[{robot.robot_id}] all FL rounds complete")
            break
        except Exception as e:                           # noqa: BLE001
            retry += 1
            osw.logger.warning(f"[{robot.robot_id}] connect failed ({e}); retry {retry}/10")
            time.sleep(5)
    r.set(f"robot_done:{robot.robot_id}", "1")


if __name__ == "__main__":
    main()
