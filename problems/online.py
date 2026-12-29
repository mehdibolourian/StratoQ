"""StratoQ, online-SEKRET, and offline heuristic-guided reward shaping."""

import json
from collections import Counter, deque
from hashlib import sha256
from math import expm1, log1p
from pathlib import Path
from shutil import copytree
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from runs import RUN_SCHEMA, announce, tqdm, write_rows, check_inputs, atomic_output
from problems.training_schedule import check_parent, learning_rate, scenario_for_episode, scenario_order

from demands import generate_demands
from problems.references import offline_traces, input_digest
from problems.gurobi import gurobi_api, gurobi_model, gurobi_status
from problems.solver_status import OnlineSolveFailure


from config import CONFIG, DEFAULT_WORKERS, RESULTS_DIR, sweep

_PPO = CONFIG["ppo"]
_TRAINING = CONFIG["training"]
CHECKPOINT_VERSION = 5
GAP_COLUMNS = ("scarq_pct", "mcrq_pct", "gap_scarq_pp", "gap_mcrq_pp", "gap_best_pp")
SLOT_COLUMNS = ("slot", "start_s", "duration_s", "requested_bits", "stratoq_bits",
                "scarq_bits", "mcrq_mean_bits", "raw_reward", "reward", "result")
REWARD_COLUMNS = (
    "slots", "slot_seconds", "win_slots", "tie_slots", "loss_slots", "reward", "mean_slot_reward", "raw_mean_slot_reward",
    "served_pct", "served_keys", "requested_keys", "scarq_reference_keys", "mcrq_reference_keys",
    *GAP_COLUMNS, "mcr_samples", "reference_seed", "input_sha256", "slot_file",
)
TRAIN_COLUMNS = (
    "episode", "topology", "trajectory", "weather", "mean_kbps", "active_demands", "phase", *REWARD_COLUMNS,
    "rolling_mean_total_reward", "rolling_episodes", "entropy_coef", "policy_entropy", "policy_before",
    "policy_after", "optimizer_steps", "update_first_episode", "update_last_episode", "learning_rate",
)
FROZEN_COLUMNS = (
    "episode", "policy", "trajectory", "topology", "weather", "mean_kbps", "active_demands",
    "seed", *REWARD_COLUMNS, "stored_keys", "peak_stored_keys",
)
SUMMARY_COLUMNS = (
    "episode", "policy", "cases", "served_keys", "requested_keys", "served_pct",
    "mean_pct", "selection_pct", "delta_served_pp", "mean_total_reward", "delta_mean_total_reward", "best_served_pct", "best_episode", *GAP_COLUMNS,
)


# State and action encoding (Fig. 6)

class _StateEncoder:
    def __init__(self, scenario):
        gnodes, hnodes, links, _, _ = scenario
        self.haps = tuple(node.tag for node in hnodes)
        self.links = tuple((link.n1.tag, link.n2.tag) for link in links)
        self.demands = tuple(
            (src.tag, dst.tag) for i, src in enumerate(gnodes) for dst in gnodes[i + 1:]
        )
        self.coordinate_max = tuple(
            float(max(1.0, max(np.max(np.abs(getattr(node, axis))) for node in gnodes + hnodes)))
            for axis in ("lg", "la")
        )
        self.state_dim = 7 * len(self.links) + 6 * len(self.demands)

    def signature(self):
        return self.haps, self.links, self.demands, self.coordinate_max

    @classmethod
    def from_signature(cls, signature):
        encoder = cls.__new__(cls)
        encoder.haps, encoder.links, encoder.demands, encoder.coordinate_max = signature
        encoder.state_dim = 7 * len(encoder.links) + 6 * len(encoder.demands)
        return encoder


class _Scenario:
    def __init__(self, scenario, encoder):
        gnodes, hnodes, links, syst, link_active = scenario
        self.raw = scenario
        self.scenario_hash = None
        self.validation_cache = {}
        nodes = gnodes + hnodes
        self.steps = len(syst.T)
        self.slot_seconds = syst.THETA
        self.link_active = np.asarray(link_active, dtype=bool).T
        self.capacity = np.array([link.K_MAX for link in links], dtype=float).T
        if self.capacity.shape != (self.steps, len(links)) or self.link_active.shape != self.capacity.shape:
            raise ValueError("Each link needs one capacity and active flag per time slot.")
        self.capacity = np.where(self.link_active, self.capacity, 0)
        if not np.isfinite(self.capacity).all() or np.any(self.capacity < 0):
            raise ValueError("Link capacities must be finite and nonnegative.")

        self.node_count = len(nodes)
        self.edge_src = np.array([nodes.index(link.n1) for link in links], dtype=int)
        self.edge_dst = np.array([nodes.index(link.n2) for link in links], dtype=int)
        self.outgoing = [np.flatnonzero(self.edge_src == n).tolist() for n in range(len(nodes))]
        self.incoming = [np.flatnonzero(self.edge_dst == n).tolist() for n in range(len(nodes))]
        gs_pairs = [(i, j) for i in range(len(gnodes)) for j in range(i + 1, len(gnodes))]
        self.demand_src, self.demand_dst = np.asarray(gs_pairs, dtype=int).T
        self.demand_count = len(gs_pairs)
        self.hap_count = len(hnodes)

        link_ids = [(nodes[i].tag, nodes[j].tag) for i, j in zip(self.edge_src, self.edge_dst)]
        demand_ids = [(nodes[i].tag, nodes[j].tag) for i, j in gs_pairs]
        self.link_slots = np.array([encoder.links.index(key) for key in link_ids])
        self.demand_slots = np.array([encoder.demands.index(key) for key in demand_ids])
        self.hap_slots = np.array([encoder.haps.index(node.tag) for node in hnodes])
        self.state_shape = (len(encoder.links), len(encoder.demands))
        self.action_shape = (len(encoder.haps), len(encoder.demands) + 1)
        self.choice_slots = np.r_[0, self.demand_slots + 1]
        self.local_choice = np.zeros(self.action_shape[1], dtype=int)
        self.local_choice[self.choice_slots] = np.arange(len(self.choice_slots))

        edges = {key: i for i, key in enumerate(link_ids)}
        self.paths = np.array([
            [(edges.get((src, h.tag), -1), edges.get((h.tag, dst), -1)) for src, dst in demand_ids]
            for h in hnodes
        ])
        self.path_active = (self.paths >= 0).all(axis=-1) & self.link_active[:, self.paths].all(axis=-1)
        self.link_features = np.zeros((self.steps, len(links), 7), dtype=np.float32)
        self.link_features[..., 1] = np.log10(1.0 + self.capacity) / _TRAINING["link_capacity_log_scale"]
        self.link_features[..., 6] = self.link_active
        self.demand_features = np.zeros((self.steps, len(gs_pairs), 6), dtype=np.float32)
        coords = np.empty((self.steps, self.node_count, 2), dtype=np.float32)
        for i, node in enumerate(nodes):
            coords[:, i, 0] = np.asarray(node.lg) / encoder.coordinate_max[0]
            coords[:, i, 1] = np.asarray(node.la) / encoder.coordinate_max[1]
        self.link_features[..., 2:4] = coords[:, self.edge_src]
        self.link_features[..., 4:6] = coords[:, self.edge_dst]
        self.demand_features[..., 1:3] = coords[:, self.demand_src]
        self.demand_features[..., 3:5] = coords[:, self.demand_dst]
        self.gnodes = gnodes
        self.syst = syst

    def state(self, time, stored, requested, active):
        n_links, n_demands = self.state_shape
        link_state = np.zeros((n_links, 7), dtype=np.float32)
        demand_state = np.zeros((n_demands, 6), dtype=np.float32)
        link_state[self.link_slots] = self.link_features[time]
        link_state[self.link_slots, 0] = np.log10(1.0 + stored) / _TRAINING["link_qkp_log_scale"]
        demand_state[self.demand_slots] = self.demand_features[time] * active[:, None]
        demand_state[self.demand_slots, 0] = np.log10(1.0 + requested) / _TRAINING["demand_rate_log_scale"]
        demand_state[self.demand_slots, 5] = active
        return np.concatenate((link_state.ravel(), demand_state.ravel()))

    def action_mask(self, feasible):
        mask = np.zeros(self.action_shape, dtype=bool)
        mask[:, 0] = True
        mask[np.ix_(self.hap_slots, self.choice_slots[1:])] = feasible
        return mask

    def selection(self, action):
        return self.local_choice[action[self.hap_slots]]


# Online-SEKRET, constraints (5) and (8)–(12)

def online_sekret(scenario, time, choice, requested, stored, *, solver=CONFIG["offline"]["solver"], time_limit=None):
    """One-slot SEKRET LP, Archive's named r_1, r_2, r_h, a variables.

    The masked HAP choices fix Z; no extra path restriction is imposed on
    stored keys. All inputs/output are in bits/s except QKP inventory (bits).
    """
    if solver == "cplex":
        from problems.online_cplex import online_sekret_cplex
        return online_sekret_cplex(scenario, time, choice, requested, stored, time_limit=time_limit)
    if solver != "gurobi":
        raise ValueError("solver must be 'gurobi' or 'cplex'.")
    gp = gurobi_api()
    GRB = gp.GRB
    E, D, N = range(len(stored)), range(len(requested)), range(scenario.node_count)
    theta = scenario.slot_seconds
    active = scenario.link_active[time]
    K_MAX = scenario.capacity[time]
    K_REQ = np.asarray(requested, dtype=float)
    Z = np.zeros((len(E), len(D)), dtype=int)
    for h, pick in enumerate(choice):
        if pick:
            d = pick - 1
            if not scenario.path_active[time, h, d] or K_REQ[d] <= 0:
                raise ValueError("The policy selected an inactive path or demand.")
            Z[scenario.paths[h, d], d] = 1
    if np.any(Z.sum(axis=1) > 1):
        raise ValueError("Multiple activations of a physical link.")
    if not np.isfinite(K_REQ).all() or np.any(K_REQ < 0) or not np.isfinite(stored).all() or np.any(stored < 0):
        raise ValueError("Invalid online demand or QKP inventory.")

    # Unavailable links retain their QKP inventory but cannot serve keys.
    with gurobi_model(gp, "Online-SEKRET") as m:
        if time_limit is not None:
            m.Params.TimeLimit = time_limit
        r_1 = m.addVars(E, D, ub={(e, d): float(K_REQ[d]) * int(Z[e, d]) for e in E for d in D}, name="r_1")
        r_2 = m.addVars(E, D, ub={(e, d): float(K_REQ[d]) if active[e] else 0.0 for e in E for d in D}, name="r_2")
        r_h = m.addVars(D, ub={d: float(K_REQ[d]) for d in D}, name="r_h")
        a = m.addVars(E, lb={e: -float(stored[e]) if active[e] else 0.0 for e in E},
                      ub={e: float(K_MAX[e] * theta) for e in E}, name="a")
        m.setObjective(theta * gp.quicksum(r_h[d] for d in D), GRB.MAXIMIZE)

        # (5) Flow conservation.
        m.addConstrs((
            gp.quicksum(r_1[e, d] + r_2[e, d] for e in scenario.outgoing[n])
            - gp.quicksum(r_1[e, d] + r_2[e, d] for e in scenario.incoming[n])
            == (r_h[d] if n == scenario.demand_src[d] else -r_h[d] if n == scenario.demand_dst[d] else 0)
            for d in D for n in N), name="flow_conservation")
        # (8) already enforced by one masked path per HAP.
        # (10)-(12) Link capacity and served-rate coordination.
        m.addConstrs((gp.quicksum(r_1[e, d] for d in D) <= float(K_MAX[e]) for e in E),
                     name="max_link_capacity")
        m.addConstrs((r_h[d] >= r_1[e, d] + r_2[e, d] for e in E for d in D),
                     name="demand_link_coordination")
        # (9) Prior QKP only; carry forward unused generated and stored keys.
        m.addConstrs((theta * gp.quicksum(r_2[e, d] for d in D) <= float(stored[e])
                      for e in E), name="qkp_min_capacity")
        m.addConstrs((a[e] == theta * (
            float(K_MAX[e]) * int(Z[e].sum()) - gp.quicksum(r_1[e, d] + r_2[e, d] for d in D))
            for e in E), name="qkp_change")
        m.optimize()
        if m.Status != GRB.OPTIMAL:
            status = gurobi_status(GRB, m.Status)
            if status == "interrupted":
                raise InterruptedError("Online-SEKRET interrupted.")
            raise OnlineSolveFailure(status, f"Online-SEKRET slot {time+1}: Gurobi status={m.Status}, runtime={m.Runtime:.1f}s.")
        served = np.array([r_h[d].X for d in D])
        next_storage = np.asarray(stored) + np.array([a[e].X for e in E])
        if np.any(next_storage < -1e-5):
            raise RuntimeError("Online-SEKRET returned negative QKP inventory.")
        return served, np.maximum(next_storage, 0.0)


# Heuristic-guided reward

def _reward(requested, served, scarq, mcrq):
    active = requested > 0
    if not active.any():
        return 0.0
    denominator = (requested[active] + _TRAINING["reward_epsilon"]).sum()
    rho = served[active].sum() / denominator
    rho_scarq = scarq[active].sum() / denominator
    rho_mcrq = mcrq[active].sum() / denominator
    low = min(rho_scarq, rho_mcrq)
    high = max(rho_scarq, rho_mcrq)
    delta = rho - high
    if delta <= 0:
        return float(delta - _TRAINING["reward_loss_penalty"] * max(0.0, low - rho))

    # The full positive branch is 1 - (1 - delta)**alpha. Only wins are shaped.
    win = min(1.0, float(delta))
    alpha = _TRAINING["alpha"]
    bonus = _TRAINING["reward_win_bonus"]
    if alpha == 1 or bonus == 0 or win == 1:
        return win
    if alpha == 2:
        return win + bonus * win * (1.0 - win)
    shaped = -expm1(alpha * log1p(-win))  # Accurate for very small margins.
    return win + bonus * (shaped - win)


# PPO actor, critic and minibatch updates

class _ResidualBlock(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden))

    def forward(self, x):
        return nn.functional.silu(x + self.layers(x))


class _ActorCritic(nn.Module):
    def __init__(self, state_dim, hap_count, choice_count, hidden=_PPO["hidden_size"]):
        super().__init__()
        self.action_shape = hap_count, choice_count
        self.encoder = nn.Sequential(nn.Linear(state_dim, hidden), nn.LayerNorm(hidden), nn.SiLU())
        self.actor = nn.Sequential(_ResidualBlock(hidden), nn.Linear(hidden, hap_count * choice_count))
        self.critic = nn.Sequential(_ResidualBlock(hidden), nn.Linear(hidden, 1))
        for layer in self.modules():
            if isinstance(layer, nn.Linear):
                nn.init.orthogonal_(layer.weight)
                nn.init.zeros_(layer.bias)
        nn.init.orthogonal_(self.actor[-1].weight, gain=_PPO["actor_gain"])

    def forward(self, states, masks):
        features = self.encoder(states)
        logits = self.actor(features).reshape(-1, *self.action_shape)
        return logits.masked_fill(~masks, -torch.inf), self.critic(features).flatten()


class _PPOAgent:
    def __init__(self, encoder, seed, device=None, *, hidden_size=_PPO["hidden_size"]):
        self.encoder = encoder
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.seed = seed
        # Match CPU initialization across consecutive runs and keep small PPO batches single-threaded.
        if self.device.type == "cpu" and torch.get_num_threads() != _PPO["cpu_threads"]:
            torch.set_num_threads(_PPO["cpu_threads"])
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.model = _ActorCritic(encoder.state_dim, len(encoder.haps), len(encoder.demands) + 1, hidden=hidden_size)
        self.model.to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=_PPO["learning_rate"])

    @torch.inference_mode()
    def act(self, state, mask, generator):
        states = torch.as_tensor(state, device=self.device).unsqueeze(0)
        masks = torch.as_tensor(mask, device=self.device).unsqueeze(0)
        logits, value = self.model(states, masks)
        if generator is None:
            return logits[0].argmax(dim=-1).cpu().numpy(), None, None
        distribution = Categorical(logits=logits[0])
        action = torch.multinomial(distribution.probs, 1, generator=generator).squeeze(-1)
        return action.cpu().numpy(), distribution.log_prob(action).sum().item(), value.item()

    def update(self, rollouts, entropy_coef, generator):
        # No return or bootstrap term crosses an episode boundary.
        batches = []
        for rollout in rollouts:
            states, masks, actions, logps, values, rewards = (x.to(self.device) for x in rollout)
            logps, values, rewards = (tensor.float() for tensor in (logps, values, rewards))
            advantages = _gae(values, rewards)
            batches.append((states, masks, actions, logps, advantages, advantages + values))
        states, masks, actions, logps, advantages, returns = (
            torch.cat(column) for column in zip(*batches)
        )
        steps = 0
        advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + _PPO["advantage_epsilon"])

        # Same joint action entropy used by PPO, measured before any optimizer steps.
        with torch.no_grad():
            logits, _ = self.model(states, masks)
            policy_entropy = Categorical(logits=logits).entropy().sum(dim=1).mean().item()
        self.model.train()
        for _ in range(_PPO["epochs"]):
            shuffled = torch.randperm(len(returns), generator=generator, device=self.device)
            for batch in shuffled.split(_PPO["batch_size"]):
                logits, estimates = self.model(states[batch], masks[batch])
                distribution = Categorical(logits=logits)
                ratio = torch.exp(distribution.log_prob(actions[batch]).sum(dim=1) - logps[batch])
                clipped = ratio.clamp(1 - _PPO["clip"], 1 + _PPO["clip"]) * advantages[batch]
                policy_loss = -torch.minimum(ratio * advantages[batch], clipped).mean()
                value_loss = nn.functional.mse_loss(estimates, returns[batch])
                entropy = distribution.entropy().sum(dim=1).mean()
                loss = policy_loss + _PPO["value_coefficient"] * value_loss - entropy_coef * entropy
                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), _PPO["max_grad_norm"], error_if_nonfinite=True)
                self.optimizer.step()
                steps += 1
        return steps, policy_entropy


def _gae(values, rewards):
    advantages = torch.empty_like(rewards)
    advantage = next_value = 0.0
    for t in reversed(range(len(rewards))):
        advantage = rewards[t] + _PPO["gamma"] * next_value - values[t] + _PPO["gamma"] * _PPO["gae_lambda"] * advantage
        advantages[t] = advantage
        next_value = values[t]
    return advantages


def _gaps(served, requested, scar, mcr):
    served, requested, scar, mcr = map(float, (served, requested, scar, mcr))
    if not requested:
        return dict.fromkeys(GAP_COLUMNS)
    return dict(scarq_pct=100 * scar / requested, mcrq_pct=100 * mcr / requested,
                gap_scarq_pp=100 * (served - scar) / requested,
                gap_mcrq_pp=100 * (served - mcr) / requested,
                gap_best_pp=100 * (served - max(scar, mcr)) / requested)


def _run_episode(agent, scenario, mean_kbps, active, rng, generator=None, references=False,
                 demands=None, solver=CONFIG["offline"]["solver"], time_limit=None, *,
                 reference_seed=CONFIG["execution"]["seed"], samples=None, output_dir=None, slot_file=None,
                 ablation=False):
    deadline = monotonic() + time_limit if time_limit and time_limit > 0 else None
    rates = demands if demands is not None else generate_demands(
        scenario.gnodes, scenario.syst, mean_kbps=mean_kbps,
        seed=int(rng.integers(2**32)) if CONFIG["demand"]["noise_std"] else None)
    requests = np.array([d.K_REQ for d in rates]).T * active
    stored = np.zeros(scenario.capacity.shape[1])
    if scenario.steps < 1 or len(requests) != scenario.steps:
        raise ValueError("Each episode needs one request vector per time slot.")
    trace_rows = []
    validating = generator is None and (references or ablation) and time_limit is None
    if references and ablation:
        raise ValueError("The service-only baseline cannot use offline references.")
    if references or ablation:
        from jobs import scenario_digest
        if output_dir is not None:
            output_dir = Path(output_dir)
        if scenario.scenario_hash is None:
            scenario.scenario_hash = scenario_digest(scenario.raw)
        if references:
            if samples is None:
                samples = _TRAINING["mcr_reference_samples"]
            cache = output_dir / "reference_cache" if output_dir and _TRAINING["cache_references"] else None
            scar_trace, mcr_trace, _ = offline_traces(
                scenario, rates, active, requests, reference_seed, samples, solver, cache)
        if not _TRAINING["save_slot_traces"] or output_dir is None:
            slot_file = None
    requested_total = float(requests.sum())
    # Equal-duration slots represent 1/N of this episode. Scale before GAE.
    weight = _TRAINING["episode_reward_scale"] / scenario.steps
    rollout = []
    wins = ties = losses = 0
    reward_total = served_total = peak_storage = scarq_total = mcrq_total = 0.0
    for t, requested in enumerate(requests):
        feasible = scenario.path_active[t] & active & (requested > 0)
        state = scenario.state(t, stored, requested, active)
        mask = scenario.action_mask(feasible)
        action, logp, value = agent.act(state, mask, generator)
        choice = scenario.selection(action)
        remaining = deadline - monotonic() if deadline is not None else None
        if remaining is not None and remaining <= 0:
            raise OnlineSolveFailure("time_limit", f"StratoQ evaluation time limit reached before slot {t+1}.")
        # Reuse a validation LP only for identical inputs on this fixed scenario.
        previous = None
        if validating:
            key = (solver, mean_kbps, t)
            inputs = (choice.tobytes(), requested.tobytes(), stored.tobytes())
            previous = scenario.validation_cache.get(key)
        if previous is not None and previous[0] == inputs:
            served, next_storage = previous[1:]
        else:
            served, next_storage = online_sekret(scenario, t, choice, requested, stored, solver=solver,
                                                 **({"time_limit": remaining} if remaining is not None else {}))
            if validating:
                scenario.validation_cache[key] = (inputs, served, next_storage)
        if references:
            # Observe the policy outcome first. The fixed traces never enter state or action masks.
            scarq, mcrq = scar_trace[t], mcr_trace[t]
            raw = _reward(requested, served, scarq, mcrq)
            reward = weight * raw
            result = "empty"
            if requested.any():
                delta = (served.sum() - max(scarq.sum(), mcrq.sum())) / requested.sum()
                if abs(delta) <= 1e-9:
                    result = "tie"
                    ties += 1
                elif delta > 0:
                    result = "win"
                    wins += 1
                else:
                    result = "loss"
                    losses += 1
            scarq_total += scarq.sum()
            mcrq_total += mcrq.sum()
        elif ablation:
            # Slot contributions sum to the fraction served over the entire episode.
            raw = float(served.sum()) / requested_total if requested_total else 0.0
            reward = _TRAINING["episode_reward_scale"] * raw
            result = "service"
        if references or ablation:
            if slot_file is not None:
                dt = scenario.slot_seconds
                bits = [float(requested.sum() * dt), float(served.sum() * dt)]
                bits += [float(scarq.sum() * dt), float(mcrq.sum() * dt)] if references else [None, None]
                trace_rows.append(dict(zip(SLOT_COLUMNS, (t, t * dt, dt, *bits, raw, reward, result), strict=True)))
            reward_total += reward
            if generator is not None:
                rollout.append((state, mask, action, logp, value, reward))
        stored = next_storage
        served_total += served.sum()
        peak_storage = max(peak_storage, stored.sum())

    metrics = {
        "win_slots": wins, "tie_slots": ties, "loss_slots": losses,
        "reward": float(reward_total),
        "mean_slot_reward": float(reward_total / scenario.steps),
        "raw_mean_slot_reward": float(reward_total / _TRAINING["episode_reward_scale"]),
        "served_pct": float(100 * served_total / requested_total) if requested_total else None,
        "served_keys": float(served_total * scenario.slot_seconds),
        "requested_keys": float(requested_total * scenario.slot_seconds),
        "stored_keys": float(stored.sum()),
        "peak_stored_keys": float(peak_storage),
        "scarq_reference_keys": float(scarq_total * scenario.slot_seconds),
        "mcrq_reference_keys": float(mcrq_total * scenario.slot_seconds),
    }

    if references:
        metrics.update(_gaps(served_total, requested_total, scarq_total, mcrq_total),
                       mcr_samples=samples, reference_seed=int(reference_seed),
                       input_sha256=input_digest(scenario.scenario_hash, requests), slot_file=slot_file)
    if ablation:
        metrics.update(dict.fromkeys((*GAP_COLUMNS, "scarq_reference_keys", "mcrq_reference_keys",
                                      "win_slots", "tie_slots", "loss_slots", "mcr_samples", "reference_seed")))
        metrics.update(input_sha256=input_digest(scenario.scenario_hash, requests), slot_file=slot_file)
    if (references or ablation) and slot_file is not None:
        write_rows(output_dir / slot_file, SLOT_COLUMNS, trace_rows)
    return rollout, metrics


# Training, checkpoints and frozen evaluations

def _save_checkpoint(agent, path, episodes, frozen, layout, curriculum, pending):
    payload = {
        "version": CHECKPOINT_VERSION,
        "ppo": dict(_PPO),
        "training": dict(_TRAINING),
        "encoder": agent.encoder.signature(),
        "seed": agent.seed,
        "layout": layout,
        "curriculum": curriculum,
        "model": agent.model.state_dict(),
        "optimizer": agent.optimizer.state_dict(),
        "episodes": episodes,
        "frozen": frozen,
        "pending_rollouts": pending,
    }
    with atomic_output(path) as file:
        torch.save(payload, file)


def _read_checkpoint(path, *, inference=False):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("version") != CHECKPOINT_VERSION and not (inference and checkpoint.get("version") in (2, 3, 4)):
        raise ValueError(f"Checkpoint {path} uses a different training format. Start a new training run.")
    return checkpoint


def load_stratoq(output_dir=RESULTS_DIR / "stratoq" / "training", *, device=None, best=False, episode=None):
    path = (Path(output_dir) / "top" / f"ep_{episode:06d}.pt" if episode is not None
            else Path(output_dir) / ("best.pt" if best else "checkpoint.pt"))
    checkpoint = _read_checkpoint(path, inference=True)
    if not checkpoint["episodes"] and "best_episode" not in checkpoint:
        raise ValueError("The checkpoint has no completed StratoQ episodes.")
    normalizers = ("link_capacity_log_scale", "link_qkp_log_scale", "demand_rate_log_scale")
    if any(checkpoint.get("training", {}).get(k) != _TRAINING[k] for k in normalizers):
        raise ValueError("Checkpoint and configured state normalization differ.")
    encoder = _StateEncoder.from_signature(checkpoint["encoder"])
    agent = _PPOAgent(encoder, checkpoint["seed"], device=device,
                      hidden_size=checkpoint.get("ppo", {}).get("hidden_size", 32))
    agent.model.load_state_dict(checkpoint["model"])
    agent.model.eval()
    episode = checkpoint.get("best_episode", len(checkpoint["episodes"]))
    announce(f"[StratoQ] Episode {episode}")
    return agent


def _validation_summary(rows, previous):
    served = sum(r["served_keys"] for r in rows)
    requested = sum(r["requested_keys"] for r in rows)
    if requested <= 0:
        raise ValueError("Frozen evaluation requires positive demand.")
    pct = 100 * served / requested
    total = sum(r["reward"] for r in rows) / len(rows)
    episode = rows[0]["episode"]
    if any(r["requested_keys"] <= 0 for r in rows):
        raise ValueError("Each validation case requires positive demand.")
    mean_pct = float(np.mean([100 * r["served_keys"] / r["requested_keys"] for r in rows]))
    score = mean_pct if _TRAINING["selection"] == "mean" else pct
    best = previous is None or score > previous["best_served_pct"]
    gaps = dict.fromkeys(GAP_COLUMNS)
    if rows[0]["scarq_reference_keys"] is not None:
        gaps = _gaps(served, requested, sum(r["scarq_reference_keys"] for r in rows),
                     sum(r["mcrq_reference_keys"] for r in rows))
    return dict(**gaps, episode=episode, policy=rows[0]["policy"], cases=len(rows), served_keys=served,
                requested_keys=requested, served_pct=pct, mean_pct=mean_pct, selection_pct=score,
                mean_total_reward=total,
                delta_served_pp=pct - previous["served_pct"] if previous else None,
                delta_mean_total_reward=total - previous["mean_total_reward"] if previous else None,
                best_served_pct=score if best else previous["best_served_pct"],
                best_episode=episode if best else previous["best_episode"])


def _validate_split(training, evaluation):
    # Compare mobility independently of weather, link capacities and scenario labels.
    def tracks(scenarios):
        return {(h.tag, s.THETA, tuple(s.T), tuple(h.lg), tuple(h.la), tuple(h.H))
                for _, haps, _, s, _ in scenarios.values() for h in haps}
    if evaluation and tracks(training).intersection(tracks(evaluation)):
        raise ValueError("A frozen HAP trajectory is also present in training. Use a separate flight trace.")


def _validate_schedule():
    one, two, end = (_TRAINING[key] for key in
                     ("one_demand_episodes", "two_demand_episodes", "curriculum_end"))
    if any(type(x) is not int for x in (one, two, end)) or not 0 <= one <= two <= end:
        raise ValueError("Require integer 0 <= one_demand_episodes <= two_demand_episodes <= curriculum_end.")
    if not 0 < _TRAINING["curriculum_low_fraction"] <= _TRAINING["curriculum_mid_fraction"] <= 1:
        raise ValueError("Require 0 < curriculum_low_fraction <= curriculum_mid_fraction <= 1.")
    alpha = _TRAINING["alpha"]
    if type(alpha) not in (int, float) or not np.isfinite(alpha) or alpha < 1:
        raise ValueError("training.alpha must be a finite number >= 1. Use 2.0 for the previous win reward.")
    if not 0 <= _TRAINING["reward_win_bonus"] <= 1:
        raise ValueError("reward_win_bonus must be between 0 and 1 for a bounded, monotone reward.")
    penalty = _TRAINING["reward_loss_penalty"]
    if not np.isfinite(penalty) or penalty < 0:
        raise ValueError("reward_loss_penalty must be finite and nonnegative.")
    if not np.isfinite(_PPO["max_grad_norm"]) or _PPO["max_grad_norm"] <= 0:
        raise ValueError("max_grad_norm must be finite and positive.")


def _active_pairs(n, episode, rng, curriculum):
    """Select the active ground-station pairs for this curriculum stage."""
    active = np.ones(n, dtype=bool)
    if episode > _TRAINING["curriculum_end"]:
        return active, "all pairs"
    if episode <= _TRAINING["one_demand_episodes"]:
        count, phase = 1, "one pair"
    else:
        middle = int(np.ceil(n * _TRAINING["curriculum_mid_fraction"]))
        if episode <= _TRAINING["two_demand_episodes"]:
            lower = int(np.ceil(n * _TRAINING["curriculum_low_fraction"]))
            upper, phase = middle, "low contention"
        else:
            lower, upper, phase = middle, n, "medium contention"
        count = int(rng.integers(lower, upper + 1))
    selected = rng.choice(n, count, replace=False)
    if not curriculum:
        return active, "all pairs"
    active[:] = False
    active[selected] = True
    return active, phase


def train_stratoq(training_scenarios, *, evaluation_scenarios=None, episodes=_TRAINING["episodes"],
                  eval_interval=_TRAINING["frozen_interval"], evaluation_mean=_TRAINING["frozen_mean_kbps"],
                  output_dir=RESULTS_DIR / "stratoq" / "training", seed=CONFIG["execution"]["seed"], resume=True,
                  device=None, workers=DEFAULT_WORKERS, curriculum=True, solver=CONFIG["offline"]["solver"],
                  evaluation_source="supplied scenarios", evaluation_seed=None, parent_dir=None, ablation=False, paired_inputs=None):
    """Collect on-policy episodes. Only the training rollouts are ever passed to PPO."""
    from jobs import scenario_digest, frozen_evaluation_rows
    if ablation:
        if parent_dir is not None:
            raise ValueError("The baseline must start from a fresh initialization.")
        curriculum = False
    limit = _TRAINING["keep_best"]
    if limit == "all":
        limit = None
    elif type(limit) is not int or limit < 1:
        raise ValueError("keep_best must be 'all' or a positive integer.")
    if isinstance(evaluation_mean, str) and evaluation_mean == "evaluation_sweep":
        evaluation_mean = sweep("evaluation_sweep")
    window = _TRAINING["reward_average_window"]
    log_interval = _TRAINING["log_interval"]
    update_interval = _PPO["update_every_episodes"]
    for name, value in dict(episodes=episodes, frozen_interval=eval_interval, reward_average_window=window,
                            log_interval=log_interval, update_every_episodes=update_interval,
                            epochs=_PPO["epochs"], batch_size=_PPO["batch_size"],
                            mcr_reference_samples=_TRAINING["mcr_reference_samples"],
                            mcr_samples=CONFIG["offline"]["mcr_samples"],
                            demand_count=_TRAINING["demand_count"]).items():
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    scale = _TRAINING["episode_reward_scale"]
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("episode_reward_scale must be finite and positive.")
    _validate_schedule()
    if _TRAINING["selection"] not in ("mean", "pooled"):
        raise ValueError("training.selection must be mean or pooled.")
    seed = int(seed)
    means = [float(x) for x in np.atleast_1d(evaluation_mean)]
    if evaluation_seed is None:
        evaluation_seed = _TRAINING["frozen_seed"]
    if evaluation_seed == -1:
        evaluation_seed = seed
    if evaluation_seed < 0 or not means or len(set(means)) != len(means) or any(
            not np.isfinite(mean) or mean <= 0 for mean in means):
        raise ValueError("Use a nonnegative evaluation seed and distinct positive finite frozen demand levels.")
    device = device or _PPO["device"]
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    keys = sorted(training_scenarios)
    if not keys or keys[0][0] != 1:
        raise ValueError("Training scenarios must include Topology 1 to define the state encoder.")
    weighted = None if ablation else scenario_order(keys, _TRAINING)
    weight_start = _TRAINING["weight_start_episode"]
    learning_rate(episodes, _PPO)  # validate before starting a run
    _validate_split(training_scenarios, evaluation_scenarios)
    encoder = _StateEncoder(training_scenarios[keys[0]])
    training = {key: _Scenario(training_scenarios[key], encoder) for key in keys}
    frozen_scenarios = {key: _Scenario(scenario, encoder)
                        for key, scenario in sorted((evaluation_scenarios or {}).items())}
    expected = {(t, weather, mean) for t, weather in frozen_scenarios for mean in means}
    layout = tuple((key, data.steps, data.slot_seconds) for key, data in training.items())
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "checkpoint.pt"
    continuation = output_dir / "continuation.pt"
    displaced = output_dir / "displaced.pt"
    episodes_path = output_dir / "episodes.csv"
    frozen_path = output_dir / "frozen.csv"
    summary_path = output_dir / "frozen_summary.csv"
    if parent_dir is not None:
        parent_dir = Path(parent_dir)
        if (parent_dir.resolve().is_relative_to(output_dir.resolve())
                or output_dir.resolve().is_relative_to(parent_dir.resolve())):
            raise ValueError("Use a separate directory for extended training.")
    if resume and episodes_path.exists() and not checkpoint_path.is_file():
        raise FileNotFoundError("Training history exists without checkpoint.pt. Restore the checkpoint to resume.")
    if not resume:
        checkpoint_path.unlink(missing_ok=True)
        continuation.unlink(missing_ok=True)
        displaced.unlink(missing_ok=True)
        (output_dir / "best.pt").unlink(missing_ok=True)
        for path in (output_dir / "top").glob("ep_*.pt"):
            path.unlink()
    inputs = {
        "version": CHECKPOINT_VERSION, "seed": seed, "curriculum": curriculum, "solver": solver,
        "ppo": dict(_PPO), "training": {k: v for k, v in _TRAINING.items() if k not in ("episodes", "log_interval", "run_ablation")},
        "offline": dict(CONFIG["offline"]), "demand": dict(CONFIG["demand"]), "episodes": episodes, "eval_interval": eval_interval,
        "evaluation_mean": means, "evaluation_seed": evaluation_seed, "evaluation_source": evaluation_source,
        "device": str(device),
        "training_scenarios": [(list(k), scenario_digest(v)) for k, v in sorted(training_scenarios.items())],
        "frozen_scenarios": [(list(k), scenario_digest(v)) for k, v in sorted((evaluation_scenarios or {}).items())],
    }
    if ablation:
        inputs["ablation"] = "uniform_service_v1"
        if paired_inputs is not None:
            original = json.loads(Path(paired_inputs).read_text())["inputs"]
            if not original["curriculum"] or original.get("ablation"):
                raise ValueError("Expected a completed guided curriculum run.")
            for field in ("episodes", "eval_interval", "seed", "solver", "ppo", "demand", "evaluation_mean",
                          "evaluation_seed", "evaluation_source", "training_scenarios", "frozen_scenarios"):
                if original[field] != json.loads(json.dumps(inputs[field])):
                    raise ValueError(f"Paired training inputs differ in {field}. Restore the main settings.")
            for field in ("demand_start_kbps", "demand_step_kbps", "demand_count", "episode_reward_scale",
                          "link_capacity_log_scale", "link_qkp_log_scale", "demand_rate_log_scale",
                          "frozen_before_training"):
                if original["training"][field] != _TRAINING[field]:
                    raise ValueError(f"Paired training settings differ in {field}.")
    extending = parent_dir is not None and not checkpoint_path.exists()
    if parent_dir is not None:
        receipt = json.loads((parent_dir / "training-inputs.json").read_text(encoding="utf-8"))
        parent_count = check_parent(receipt, inputs, RUN_SCHEMA)
        inputs["parent_sha256"] = sha256((parent_dir / "checkpoint.pt").read_bytes()).hexdigest()
    check_inputs(output_dir / "training-inputs.json", inputs, resume=resume, allow_extension=True)
    agent = _PPOAgent(encoder, seed, device=device)
    episode_rows, frozen_rows, pending = [], [], []

    def save():
        _save_checkpoint(agent, checkpoint_path, episode_rows, frozen_rows, layout, curriculum, pending)

    restore_ranking = False
    if extending or (resume and checkpoint_path.is_file()):
        checkpoint = _read_checkpoint(parent_dir / "checkpoint.pt" if extending else checkpoint_path)
        if (checkpoint["encoder"], checkpoint["layout"], checkpoint["seed"]) != (encoder.signature(), layout, seed):
            raise ValueError("The checkpoint uses different training scenarios or seed. Use resume=False to retrain.")
        if checkpoint["curriculum"] != curriculum:
            raise ValueError("The checkpoint uses a different curriculum setting. Use a separate output directory.")
        count = len(checkpoint["episodes"])
        if count > episodes:
            raise ValueError("The checkpoint is beyond the requested episode limit.")
        if (not extending and count < episodes and count > 1 and count % eval_interval
                and any(row["episode"] == count for row in checkpoint["frozen"]) and not continuation.exists()):
            raise ValueError("Missing continuation.pt for the previous final validation.")
        if not extending and count < episodes and continuation.exists():
            # Restore the state before the old limit forced an update or validation.
            state = _read_checkpoint(continuation)
            if len(state["episodes"]) == count + 1:
                continuation.unlink()  # The last episode was never committed.
            elif (len(state["episodes"]) != count or state["seed"] != seed or state["layout"] != layout
                  or state["encoder"] != encoder.signature() or state["curriculum"] != curriculum):
                raise ValueError("The continuation state does not match the checkpoint.")
            else:
                checkpoint = state
                restore_ranking = True
            del state
        agent.model.load_state_dict(checkpoint["model"])
        agent.optimizer.load_state_dict(checkpoint["optimizer"])
        episode_rows, frozen_rows, pending = checkpoint["episodes"], checkpoint["frozen"], checkpoint["pending_rollouts"]
        if [r["episode"] for r in episode_rows] != list(range(1, len(episode_rows) + 1)):
            raise ValueError("Checkpoint contains missing or duplicate episodes.")
        if len(pending) != (len(episode_rows) % update_interval if len(episode_rows) < episodes else 0):
            raise ValueError("Checkpoint has inconsistent pending PPO episodes.")
        frozen_keys = [(r["episode"], r["topology"], r["weather"], r["mean_kbps"]) for r in frozen_rows]
        if len(frozen_keys) != len(set(frozen_keys)) or any(
            episode < 0 or episode > len(episode_rows) or (topology, weather, mean) not in expected
            for episode, topology, weather, mean in frozen_keys
        ):
            raise ValueError("Checkpoint contains invalid frozen evaluation rows.")
        del checkpoint
        if extending:
            if len(episode_rows) != parent_count or pending:
                raise ValueError("Parent checkpoint is incomplete or has pending PPO rollouts.")
            for folder in ("slots", "reference_cache", "top"):
                if (parent_dir / folder).is_dir():
                    copytree(parent_dir / folder, output_dir / folder, dirs_exist_ok=True)
            if frozen_rows:
                with atomic_output(output_dir / "best.pt") as stream:
                    stream.write((parent_dir / "best.pt").read_bytes())
            for row in episode_rows:
                row.setdefault("learning_rate", _PPO["learning_rate"] if row["optimizer_steps"] else None)
            save()
            announce(f"[StratoQ] Continued model and optimizer from episode {parent_count} | {parent_dir}")
    else:
        save()
    recent = deque((r["reward"] for r in episode_rows[-window:]), maxlen=window)
    policy = episode_rows[-1]["policy_after"] if episode_rows else 0
    write_rows(episodes_path, TRAIN_COLUMNS, episode_rows)
    write_rows(frozen_path, FROZEN_COLUMNS, frozen_rows)
    summaries = []
    grouped = {}
    for row in frozen_rows:
        grouped.setdefault(row["episode"], []).append(row)
    for group in grouped.values():
        if len(group) == len(expected):
            summaries.append(_validation_summary(group, summaries[-1] if summaries else None))
    write_rows(summary_path, SUMMARY_COLUMNS, summaries)
    label = "Baseline" if ablation else "StratoQ"
    if restore_ranking:
        top = output_dir / "top"
        (top / f"ep_{count:06d}.pt").unlink(missing_ok=True)
        if displaced.exists():
            prior = _read_checkpoint(displaced)["best_episode"]
            displaced.replace(top / f"ep_{prior:06d}.pt")
        if summaries:
            best = top / f"ep_{summaries[-1]['best_episode']:06d}.pt"
            with atomic_output(output_dir / "best.pt") as file:
                file.write(best.read_bytes())
        else:
            (output_dir / "best.pt").unlink(missing_ok=True)
        for trace in (output_dir / "slots" / "frozen").glob(f"ep_{count:06d}_*.csv"):
            trace.unlink()
        save()
        continuation.unlink()

    def save_best(summary):
        ranked = sorted(summaries, key=lambda row: (-row["selection_pct"], row["episode"]))
        keep = {row["episode"] for row in ranked[:limit]}
        episode = summary["episode"]
        if episode not in keep:
            return
        directory = output_dir / "top"
        path = directory / f"ep_{episode:06d}.pt"
        if not path.exists():
            with atomic_output(path) as file:
                torch.save(dict(version=CHECKPOINT_VERSION, encoder=encoder.signature(), model=agent.model.state_dict(),
                                seed=seed, training=inputs["training"], ppo=dict(_PPO), episodes=[],
                                best_episode=episode, served_pct=summary["served_pct"],
                                selection_pct=summary["selection_pct"]), file)
        if summary["best_episode"] == episode:
            with atomic_output(output_dir / "best.pt") as file:
                file.write(path.read_bytes())
        for old in directory.glob("ep_*.pt"):
            if int(old.stem[3:]) not in keep:
                if episode == episodes and continuation.exists():
                    old.replace(displaced)
                else:
                    old.unlink()

    if summaries and summaries[-1]["episode"] == len(episode_rows):
        save_best(summaries[-1])

    def finish_evaluation(episode):
        if not frozen_scenarios or (episode == 0 and not _TRAINING["frozen_before_training"]):
            return
        if episode not in (0, 1, episodes) and episode % eval_interval:
            return
        rows = grouped.setdefault(episode, [])
        done = {(row["topology"], row["weather"], row["mean_kbps"]) for row in rows}
        if done == expected:
            return
        agent.model.eval()
        started = monotonic()
        with tqdm(total=len(expected), initial=len(done), desc=f"{label} validation {episode}",
                  unit="case", leave=False, miniters=1) as bar:
            for mean in means:
                for (topology, weather), scenario in frozen_scenarios.items():
                    if (topology, weather, mean) in done:
                        continue
                    bar.set_postfix_str(f"T{topology} | {weather} | {mean:g} kb/s")
                    row, = frozen_evaluation_rows(
                        agent, {(topology, weather): scenario}, mean, episode, evaluation_seed,
                        solver=solver, output_dir=output_dir, ablation=ablation)
                    row.update(policy=policy, trajectory=evaluation_source, seed=evaluation_seed,
                               active_demands=scenario.demand_count, slots=scenario.steps, slot_seconds=scenario.slot_seconds)
                    rows.append(row)
                    frozen_rows.append(row)
                    save()
                    write_rows(frozen_path, FROZEN_COLUMNS, [row], append=True)
                    bar.update(1)
        summary = _validation_summary(rows, summaries[-1] if summaries else None)
        summaries.append(summary)
        save_best(summary)
        write_rows(summary_path, SUMMARY_COLUMNS, [summary], append=True)
        announce(f"Validation {episode} | {len(rows)} cases | {summary['selection_pct']:.2f}% | "
                 f"best {summary['best_served_pct']:.2f}% @ {summary['best_episode']} | {monotonic()-started:.0f}s")

    announce(f"{label} | {len(episode_rows)}/{episodes} episodes | {len(keys)} training scenarios | "
             f"{len(expected)} validation cases ({len(frozen_scenarios)} scenarios × {len(means)} demand levels)")
    finish_evaluation(len(episode_rows))
    if len(episode_rows) >= episodes:
        announce(f"{label} {episodes} episodes already complete")
    else:
        announce(f"{label} | Training episode {len(episode_rows) + 1}/{episodes}")
    # The episode log determines the next draw even after an interrupted run.
    visits = Counter((r["topology"], r["weather"]) for r in episode_rows)
    weather_names = sorted({key[2] if len(key) > 2 else "Clear Sky" for key in keys})
    demand_count = _TRAINING["demand_count"]
    for index in range(len(episode_rows), episodes):
        episode = index + 1
        if ablation:
            key = keys[np.random.default_rng([seed, episode, 2]).integers(len(keys))]
        else:
            key = scenario_for_episode(keys, weighted, weight_start, seed, episode)
        topology, date = key[:2]
        weather = key[2] if len(key) == 3 else "Clear Sky"
        scenario = training[key]
        rng = np.random.default_rng([seed, episode, 1])
        generator = torch.Generator(device=agent.device).manual_seed(seed + episode)
        if ablation:
            demand_index = rng.integers(demand_count)
            active, phase = np.ones(scenario.demand_count, dtype=bool), "all pairs"
        else:
            cycle, offset = divmod(visits[topology, weather], demand_count)
            order = np.random.default_rng([seed, 3, topology, weather_names.index(weather), cycle])
            demand_index = order.permutation(demand_count)[offset]
            visits[topology, weather] += 1
            active, phase = _active_pairs(scenario.demand_count, episode, rng, curriculum)
        mean = _TRAINING["demand_start_kbps"] + _TRAINING["demand_step_kbps"] * demand_index
        entropy = max(_PPO["entropy_minimum"], _PPO["entropy_initial"] * _PPO["entropy_decay"] ** index)
        agent.model.eval()
        rollout, metrics = _run_episode(
            agent, scenario, mean, active, rng, generator, references=not ablation, ablation=ablation, solver=solver,
            reference_seed=seed, output_dir=output_dir, slot_file=f"slots/train/ep_{episode:06d}.csv")
        # CPU tensors make partial on-policy batches safe for weights_only checkpoint loading.
        pending.append(tuple(torch.as_tensor(np.asarray(column)) for column in zip(*rollout)))
        recent.append(metrics["reward"])
        row = dict(episode=episode, topology=topology, trajectory=date, weather=weather, phase=phase,
                   mean_kbps=float(mean), active_demands=int(active.sum()), entropy_coef=entropy,
                   policy_entropy=None, learning_rate=None,
                   slots=scenario.steps, slot_seconds=scenario.slot_seconds, policy_before=policy, policy_after=policy,
                   optimizer_steps=0, update_first_episode=None, update_last_episode=None,
                   rolling_mean_total_reward=sum(recent) / len(recent), rolling_episodes=len(recent), **metrics)
        episode_rows.append(row)
        partial = episode == episodes and len(pending) < update_interval
        if partial:
            _save_checkpoint(agent, continuation, episode_rows, frozen_rows, layout, curriculum, pending)
        if len(pending) == update_interval or partial:
            first = episode - len(pending) + 1
            rate = learning_rate(episode, _PPO)
            for group in agent.optimizer.param_groups:
                group["lr"] = rate
            steps, policy_entropy = agent.update(pending, entropy, generator)
            agent.model.eval()
            pending.clear()
            policy += 1
            row.update(policy_after=policy, optimizer_steps=steps, policy_entropy=policy_entropy,
                       learning_rate=rate, update_first_episode=first, update_last_episode=episode)
        if episode == episodes and not partial and frozen_scenarios and episode > 1 and episode % eval_interval:
            _save_checkpoint(agent, continuation, episode_rows, frozen_rows, layout, curriculum, pending)
        save()
        write_rows(episodes_path, TRAIN_COLUMNS, [row], append=True)
        if episode in (1, episodes) or episode % log_interval == 0:
            gap = f" | gap {row['gap_best_pp']:+.2f} pp" if row["gap_best_pp"] is not None else ""
            served = f"{row['served_pct']:.1f}%" if row["served_pct"] is not None else "n/a"
            announce(f"[{episode}/{episodes} {100*episode/episodes:.1f}%] T{topology} | {weather} | "
                     f"{mean:.2f} kb/s | {row['served_keys']/1e9:.3f} Gb {served}{gap} | "
                     f"R {row['reward']:+.2f} | avg {row['rolling_mean_total_reward']:+.2f}")
        finish_evaluation(episode)
    agent.model.eval()
    return agent
