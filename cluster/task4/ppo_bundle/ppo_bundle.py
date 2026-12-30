"""E9 — the un-federated state of a PPO learner: bundle size per component and
a bit-exact save/restore/resume check (no fleet). Shows that the bundle
definition (what aggregation does not replicate) carries over from SAC to an
on-policy algorithm, and how its size changes.

PPO split, matching the SAC split of the paper:
  federated (FedAvg):    the policy network (mean MLP + log_std)
  bundle (un-federated): value network, both Adam optimizers, observation
                         normalizer, rollout buffer (empty at a round boundary,
                         full if the robot migrates mid-rollout), RNG states

Same network shapes as the task2 SAC (Hopper: obs 11, act 3, 2x256 MLPs) and
the same per-round rollout length (STEPS_PER_ROUND = 1000).

    python3 ppo_bundle.py --out ppo_bundle_out [--env Hopper-v4]
"""
from __future__ import annotations

import argparse
import io
import json
import os
import pickle
import time

import numpy as np
import torch
import torch.nn as nn

OBS, ACT, HID, STEPS = 11, 3, 256, 1000


def mlp(i, o):
    return nn.Sequential(nn.Linear(i, HID), nn.Tanh(), nn.Linear(HID, HID), nn.Tanh(),
                         nn.Linear(HID, o))


class PPO:
    def __init__(self, seed=0):
        torch.manual_seed(seed)
        self.pi = mlp(OBS, ACT)
        self.log_std = nn.Parameter(torch.zeros(ACT))
        self.v = mlp(OBS, 1)
        self.pi_opt = torch.optim.Adam(list(self.pi.parameters()) + [self.log_std], lr=3e-4)
        self.v_opt = torch.optim.Adam(self.v.parameters(), lr=1e-3)
        self.obs_mean, self.obs_var, self.obs_count = np.zeros(OBS), np.ones(OBS), 1e-4
        self.updates = 0

    def dist(self, o):
        return torch.distributions.Normal(self.pi(o), self.log_std.exp())

    def update(self, buf):
        o = torch.as_tensor(buf["obs"], dtype=torch.float32)
        a = torch.as_tensor(buf["act"], dtype=torch.float32)
        old = torch.as_tensor(buf["logp"], dtype=torch.float32)
        adv = torch.as_tensor(buf["adv"], dtype=torch.float32)
        ret = torch.as_tensor(buf["ret"], dtype=torch.float32)
        for _ in range(10):
            ratio = (self.dist(o).log_prob(a).sum(-1) - old).exp()
            loss = -torch.min(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean()
            self.pi_opt.zero_grad(); loss.backward(); self.pi_opt.step()
            vl = ((self.v(o).squeeze(-1) - ret) ** 2).mean()
            self.v_opt.zero_grad(); vl.backward(); self.v_opt.step()
        self.updates += 1

    def federated(self):
        return {"pi": self.pi.state_dict(), "log_std": self.log_std.detach().clone()}

    def bundle(self):
        return {"v": self.v.state_dict(), "pi_opt": self.pi_opt.state_dict(),
                "v_opt": self.v_opt.state_dict(),
                "obs_norm": (self.obs_mean, self.obs_var, self.obs_count),
                "updates": self.updates, "torch_rng": torch.get_rng_state()}


def rollout(agent, env, rng):
    obs = np.zeros((STEPS, OBS), np.float32); act = np.zeros((STEPS, ACT), np.float32)
    logp = np.zeros(STEPS, np.float32); rew = np.zeros(STEPS, np.float32)
    val = np.zeros(STEPS, np.float32); done = np.zeros(STEPS, np.float32)
    o = env.reset(seed=0)[0] if env else rng.standard_normal(OBS)
    for t in range(STEPS):
        ot = torch.as_tensor(o, dtype=torch.float32)
        with torch.no_grad():
            d = agent.dist(ot); a = d.sample()
            logp[t] = d.log_prob(a).sum().item(); val[t] = agent.v(ot).item()
        obs[t], act[t] = o, a.numpy()
        if env:
            o, r, term, trunc, _ = env.step(np.clip(a.numpy(), -1, 1))
            rew[t], done[t] = r, float(term or trunc)
            if term or trunc:
                o = env.reset()[0]
        else:
            o, rew[t], done[t] = rng.standard_normal(OBS), rng.standard_normal(), float(rng.random() < .01)
    adv = rew - val
    return {"obs": obs, "act": act, "logp": logp, "rew": rew, "val": val, "done": done,
            "adv": (adv - adv.mean()) / (adv.std() + 1e-8), "ret": rew + val}


def nbytes(obj) -> int:
    b = io.BytesIO()
    torch.save(obj, b)
    return b.getbuffer().nbytes


def flat(sd, prefix=""):
    out = {}
    if torch.is_tensor(sd):
        out[prefix] = sd
    elif isinstance(sd, dict):
        for k, v in sd.items():
            out.update(flat(v, f"{prefix}.{k}"))
    elif isinstance(sd, (list, tuple)):
        for i, v in enumerate(sd):
            out.update(flat(v, f"{prefix}[{i}]"))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="ppo_bundle_out")
    p.add_argument("--env", default="Hopper-v4")
    p.add_argument("--rounds", type=int, default=5)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    try:
        import gymnasium as gym
        env = gym.make(a.env)
    except Exception as e:                                   # noqa: BLE001
        print(f"no {a.env} ({e!r}); using random transitions (sizes are the same)")
        env = None
    rng = np.random.default_rng(0)
    agent = PPO()
    for _ in range(a.rounds):
        buf = rollout(agent, env, rng)
        agent.update(buf)
    mid = rollout(agent, env, rng)                           # a full, not yet used rollout

    comp = {"federated: policy (pi + log_std)": nbytes(agent.federated()),
            "value network": nbytes(agent.v.state_dict()),
            "policy optimizer (Adam)": nbytes(agent.pi_opt.state_dict()),
            "value optimizer (Adam)": nbytes(agent.v_opt.state_dict()),
            "obs normalizer + counters + RNG": nbytes({k: agent.bundle()[k] for k in
                                                       ("obs_norm", "updates", "torch_rng")}),
            "rollout buffer (mid-rollout only)": len(pickle.dumps(mid, protocol=5))}
    at_boundary = sum(v for k, v in comp.items() if not k.startswith(("federated", "rollout")))

    # bit-exact save / restore / resume
    t = time.perf_counter()
    torch.save(agent.bundle(), os.path.join(a.out, "ppo_state.pt"))
    torch.save(agent.federated(), os.path.join(a.out, "policy.pt"))
    with open(os.path.join(a.out, "rollout.pkl"), "wb") as f:
        pickle.dump(mid, f, protocol=5)
    save_ms = (time.perf_counter() - t) * 1000
    b = PPO(seed=123)                                         # different init on purpose
    sd = torch.load(os.path.join(a.out, "ppo_state.pt"), weights_only=False)
    b.v.load_state_dict(sd["v"]); b.pi_opt.load_state_dict(sd["pi_opt"])
    b.v_opt.load_state_dict(sd["v_opt"])
    b.obs_mean, b.obs_var, b.obs_count = sd["obs_norm"]; b.updates = sd["updates"]
    fed = torch.load(os.path.join(a.out, "policy.pt"), weights_only=False)   # from FedAvg
    b.pi.load_state_dict(fed["pi"])
    with torch.no_grad():
        b.log_std.copy_(fed["log_std"])
    b.pi_opt.load_state_dict(sd["pi_opt"])                    # re-bind after params set
    ref, got = flat(agent.bundle()), flat(b.bundle())
    exact = sum(k in got and torch.equal(v, got[k]) for k, v in ref.items())
    torch.set_rng_state(sd["torch_rng"]); b.update(mid)
    torch.set_rng_state(agent.bundle()["torch_rng"]); agent.update(mid)
    resume_equal = all(torch.equal(x, y) for x, y in zip(flat(agent.federated()).values(),
                                                        flat(b.federated()).values()))
    res = {"components_bytes": comp, "bundle_at_round_boundary_bytes": at_boundary,
           "bundle_mid_rollout_bytes": at_boundary + comp["rollout buffer (mid-rollout only)"],
           "tensors": len(ref), "tensors_bit_exact": exact,
           "resume_bit_identical_next_update": bool(resume_equal), "save_ms": round(save_ms, 1),
           "env": a.env if env else "random"}
    json.dump(res, open(os.path.join(a.out, "ppo_bundle.json"), "w"), indent=1)
    for k, v in comp.items():
        print(f"  {k:38s} {v / 1024:9.1f} KB")
    print(f"  bundle at round boundary {at_boundary / 2**20:.2f} MB, mid-rollout "
          f"{res['bundle_mid_rollout_bytes'] / 2**20:.2f} MB; bit-exact {exact}/{len(ref)}; "
          f"resume identical: {resume_equal}")


if __name__ == "__main__":
    main()
