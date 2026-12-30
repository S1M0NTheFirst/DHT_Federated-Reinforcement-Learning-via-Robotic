"""E5 — cross-GPU restore of the DHT-FRL state bundle (no fleet).

The bundle is application-level (torch state_dicts + the replay arrays), so a
learner trained on one GPU must resume on a different GPU model. This script
proves it for every ordered pair of the GPUs we have (P100, RTX 3090, RTX 4080):

  save     on GPU X: build the task2 SAC on cuda, fill a replay buffer, train
           TRAIN_STEPS updates, save the bundle exactly as the worker does
           (sac_state.pt + replay_buffer.pkl + manifest.json) plus reference
           outputs: deterministic actions and twin-Q values on 256 fixed
           observations, computed on X.
  restore  on GPU Y, for every saved bundle: load (map_location=cuda:Y), check
           every tensor is bit-identical to the saved one, recompute the
           reference outputs on Y (max |diff| vs X; GPU math differs slightly
           across architectures, so this is reported, not required to be 0),
           then resume training CONTINUE_STEPS updates (optimizer state loads
           and works).
  report   merge restore_<Y>.json files into an X->Y matrix (CSV + text).

Usage (copy the bundle_<X>/ dirs to every machine between save and restore):
    python3 bundle_xgpu.py save    --label p100   --out bundles/
    python3 bundle_xgpu.py restore --label rtx4080 --bundles bundles/ --out results/
    python3 bundle_xgpu.py report  --results results/
TASK2_WORKER_DIR points at cluster/task2/worker (default: ../../task2/worker).
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import pickle
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get("TASK2_WORKER_DIR",
                                  os.path.join(HERE, "..", "..", "task2", "worker")))
import sac as sac_mod              # noqa: E402  task2 SAC, unchanged
import replay_buffer as rb_mod     # noqa: E402

TRAIN_STEPS, CONTINUE_STEPS, FILL, PROBE_N = 200, 50, 20_000, 256


def use_cuda() -> torch.device:
    if not torch.cuda.is_available():
        sys.exit("CUDA not available: run this on a GPU node")
    dev = torch.device("cuda:0")
    sac_mod.DEVICE = dev           # task2 forces CPU; the bundle code is device-agnostic
    rb_mod.DEVICE = dev
    return dev


def probe_obs() -> torch.Tensor:
    g = np.random.default_rng(20260710)
    return torch.as_tensor(g.standard_normal((PROBE_N, sac_mod.OBS_DIM)), dtype=torch.float32)


def reference(agent, dev) -> dict:
    o = probe_obs().to(dev)
    with torch.no_grad():
        a = agent.actor.act_deterministic(o)
        q1, q2 = agent.critic1(o, a), agent.critic2(o, a)
    return {"act": a.cpu().numpy(), "q1": q1.cpu().numpy(), "q2": q2.cpu().numpy()}


def flat_state(sd) -> dict:
    """name -> CPU tensor for every tensor in a (nested) state dict."""
    out = {}

    def walk(prefix, v):
        if torch.is_tensor(v):
            out[prefix] = v.detach().cpu()
        elif isinstance(v, dict):
            for k, x in v.items():
                walk(f"{prefix}.{k}", x)
        elif isinstance(v, (list, tuple)):
            for i, x in enumerate(v):
                walk(f"{prefix}[{i}]", x)
    walk("", sd)
    return out


def cmd_save(a) -> None:
    dev = use_cuda()
    torch.manual_seed(1)
    agent = sac_mod.SAC()
    buf = rb_mod.ReplayBuffer(sac_mod.OBS_DIM, sac_mod.ACT_DIM, 100_000, seed=1)
    g = np.random.default_rng(1)
    for _ in range(FILL):
        buf.add(g.standard_normal(sac_mod.OBS_DIM), np.tanh(g.standard_normal(sac_mod.ACT_DIM)),
                g.standard_normal(), g.standard_normal(sac_mod.OBS_DIM), g.random() < 0.01)
    for _ in range(TRAIN_STEPS):
        agent.update(buf.sample(256))
    d = os.path.join(a.out, f"bundle_{a.label}")
    os.makedirs(d, exist_ok=True)
    t = time.perf_counter()
    torch.save(agent.state_dict(), os.path.join(d, "sac_state.pt"))
    with open(os.path.join(d, "replay_buffer.pkl"), "wb") as f:
        pickle.dump(buf.state_dict(), f, protocol=pickle.HIGHEST_PROTOCOL)
    save_ms = (time.perf_counter() - t) * 1000
    np.savez(os.path.join(d, "reference.npz"), **reference(agent, dev))
    sizes = {n: os.path.getsize(os.path.join(d, n)) for n in ("sac_state.pt", "replay_buffer.pkl")}
    json.dump({"label": a.label, "gpu": torch.cuda.get_device_name(0),
               "torch": torch.__version__, "cuda": torch.version.cuda,
               "train_step": agent.train_step, "replay_entries": len(buf),
               "bytes": sizes, "save_ms": round(save_ms, 1)},
              open(os.path.join(d, "manifest.json"), "w"), indent=1)
    print(f"saved {d}: {torch.cuda.get_device_name(0)}, {sum(sizes.values())/2**20:.2f} MB")


def cmd_restore(a) -> None:
    dev = use_cuda()
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for d in sorted(glob.glob(os.path.join(a.bundles, "bundle_*"))):
        man = json.load(open(os.path.join(d, "manifest.json")))
        row = {"src": man["label"], "src_gpu": man["gpu"], "dst": a.label,
               "dst_gpu": torch.cuda.get_device_name(0), "ok": 0, "error": ""}
        try:
            t = time.perf_counter()
            sd = torch.load(os.path.join(d, "sac_state.pt"), map_location=dev, weights_only=False)
            agent = sac_mod.SAC()
            agent.load_state_dict(sd)
            buf = rb_mod.ReplayBuffer(sac_mod.OBS_DIM, sac_mod.ACT_DIM, 100_000)
            buf.load_state_dict(pickle.load(open(os.path.join(d, "replay_buffer.pkl"), "rb")))
            row["load_ms"] = round((time.perf_counter() - t) * 1000, 1)
            saved = flat_state(torch.load(os.path.join(d, "sac_state.pt"), map_location="cpu",
                                          weights_only=False))
            now = flat_state(agent.state_dict())
            row["tensors"] = len(saved)
            row["tensors_bit_exact"] = sum(k in now and torch.equal(v, now[k])
                                           for k, v in saved.items())
            row["train_step_ok"] = int(agent.train_step == man["train_step"])
            row["replay_ok"] = int(len(buf) == man["replay_entries"])
            ref = np.load(os.path.join(d, "reference.npz"))
            out = reference(agent, dev)
            for k in ("act", "q1", "q2"):
                row[f"max_abs_diff_{k}"] = float(np.max(np.abs(out[k] - ref[k])))
            losses = [agent.update(buf.sample(256)) for _ in range(CONTINUE_STEPS)]
            row["continued_steps"] = agent.train_step - man["train_step"]
            row["continue_finite"] = int(all(np.isfinite(x["critic_loss"]) for x in losses))
            row["ok"] = int(row["tensors_bit_exact"] == row["tensors"] and row["train_step_ok"]
                            and row["replay_ok"] and row["continue_finite"])
        except Exception as e:                              # noqa: BLE001
            row["error"] = repr(e)[:300]
        rows.append(row)
        print(f"{row['src']:>8} -> {row['dst']:<8} ok={row['ok']} "
              f"bit_exact={row.get('tensors_bit_exact')}/{row.get('tensors')} "
              f"act_diff={row.get('max_abs_diff_act', float('nan')):.2e} {row['error']}")
    json.dump(rows, open(os.path.join(a.out, f"restore_{a.label}.json"), "w"), indent=1)


def cmd_report(a) -> None:
    rows = []
    for p in sorted(glob.glob(os.path.join(a.results, "restore_*.json"))):
        rows += json.load(open(p))
    keys = sorted({k for r in rows for k in r})
    with open(os.path.join(a.results, "xgpu_matrix.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    srcs = sorted({r["src"] for r in rows})
    dsts = sorted({r["dst"] for r in rows})
    print("src \\ dst " + " ".join(f"{d:>9}" for d in dsts))
    for s in srcs:
        cells = []
        for d in dsts:
            r = next((x for x in rows if x["src"] == s and x["dst"] == d), None)
            cells.append(f"{'ok' if r and r['ok'] else ('FAIL' if r else '-'):>9}")
        print(f"{s:>9} " + " ".join(cells))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["save", "restore", "report"])
    p.add_argument("--label", default="")
    p.add_argument("--out", default="xgpu")
    p.add_argument("--bundles", default="xgpu")
    p.add_argument("--results", default="xgpu")
    a = p.parse_args()
    {"save": cmd_save, "restore": cmd_restore, "report": cmd_report}[a.mode](a)


if __name__ == "__main__":
    main()
