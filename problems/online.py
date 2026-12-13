"""StratoQ, online-SEKRET, and the online SCAR-Q and MCR-Q references."""

import csv
import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from torch import nn
from torch.distributions import Categorical
from runs import announce, tqdm

from demands import generate_demands


from config import CONFIG, DEFAULT_WORKERS, RESULTS_DIR

_PPO = CONFIG["ppo"]
_TRAINING = CONFIG["training"]
CHECKPOINT_VERSION = 1
EVAL_COLUMNS = (
    "topology", "weather", "algorithm", "mean_kbps", "sample", "served_keys",
    "requested_keys", "stored_keys", "peak_stored_keys", "status", "objective_bound", "mip_gap",
)
TRAIN_COLUMNS = (
    "episode", "topology", "trajectory", "mean_kbps", "active_demands", "reward", "mean_reward",
    "entropy_coef", "served_keys", "requested_keys", "scarq_reference_keys", "mcrq_reference_keys",
)
FROZEN_COLUMNS = (
    "episode", "topology", "weather", "mean_kbps", "reward", "served_keys", "requested_keys",
    "stored_keys", "peak_stored_keys", "scarq_reference_keys", "mcrq_reference_keys",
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
        self.link_features[..., 1] = np.log10(1.0 + self.capacity) / 6.0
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
        link_state[self.link_slots, 0] = np.log10(1.0 + stored) / 8.0
        demand_state[self.demand_slots] = self.demand_features[time] * active[:, None]
        demand_state[self.demand_slots, 0] = np.log10(1.0 + requested) / 5.0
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

def _max_flow(src, dst, capacity, source, sink, limit, node_count):
    """Single-demand continuous max flow with a demand cap."""
    adjacency = [[] for _ in range(node_count)]
    residual = np.zeros(2 * len(capacity))
    residual[::2] = capacity
    for e in np.flatnonzero(capacity > 0):
        adjacency[src[e]].append((dst[e], 2 * e))
        adjacency[dst[e]].append((src[e], 2 * e + 1))
    total = 0.0
    while total < limit:
        parent = {source: None}
        queue = deque([source])
        while queue and sink not in parent:
            node = queue.popleft()
            for neighbor, edge in adjacency[node]:
                if residual[edge] > 0 and neighbor not in parent:
                    parent[neighbor] = node, edge
                    queue.append(neighbor)
        if sink not in parent:
            break
        path = []
        node = sink
        while node != source:
            node, edge = parent[node]
            path.append(edge)
        step = min(limit - total, *(residual[edge] for edge in path))
        for edge in path:
            residual[edge] -= step
            residual[edge ^ 1] += step
        total += step
    return total, residual[1::2]


def _multicommodity_flow(scenario, owner, fresh, stored_rate, requested):
    source, target = scenario.edge_src, scenario.edge_dst
    active_demands = np.flatnonzero(requested > 0)
    possible = (stored_rate > 0) | (fresh > 0)
    reach = np.eye(scenario.node_count, dtype=bool)
    reach[source[possible], target[possible]] = True
    for k in range(scenario.node_count):
        reach |= reach[:, k, None] & reach[k, None, :]
    active_demands = active_demands[reach[scenario.demand_src[active_demands], scenario.demand_dst[active_demands]]]
    served = np.zeros_like(requested)
    if len(active_demands) == 0:
        return served, np.zeros_like(fresh)
    if len(active_demands) == 1:
        d = active_demands[0]
        capacity = stored_rate + np.where(owner == d, fresh, 0.0)
        served[d], flows = _max_flow(
            source, target, capacity, scenario.demand_src[d], scenario.demand_dst[d],
            requested[d], scenario.node_count,
        )
        return served, flows

    demand_src = scenario.demand_src[active_demands]
    demand_dst = scenario.demand_dst[active_demands]
    available = (stored_rate > 0) | ((fresh > 0) & (owner == active_demands[:, None]))
    reachable = reach[demand_src[:, None], source] & reach[target, demand_dst[:, None]]
    useful = available & reachable & (source != demand_dst[:, None]) & (target != demand_src[:, None])
    d, e = np.nonzero(useful)
    demand_count, link_count = len(active_demands), len(source)
    n_flows = len(e)
    col, served_col = np.arange(n_flows), n_flows + np.arange(demand_count)
    offset = d * scenario.node_count
    served_offset = np.arange(demand_count) * scenario.node_count
    balance = coo_matrix((
        np.r_[np.ones(n_flows), -np.ones(n_flows), -np.ones(demand_count), np.ones(demand_count)],
        (np.r_[offset + source[e], offset + target[e], served_offset + demand_src, served_offset + demand_dst],
         np.r_[col, col, served_col, served_col]),
    ), shape=(demand_count * scenario.node_count, n_flows + demand_count)).tocsc()

    # Fresh keys belong to the demand activating the link. Each link flow is
    # also bounded by the end-to-end rate served to that demand.
    shared = (fresh[e] > 0) & (owner[e] != active_demands[d])
    flow_rows = 2 * link_count + col
    capacity = coo_matrix((
        np.r_[np.ones(2 * n_flows + np.count_nonzero(shared)), -np.ones(n_flows)],
        (np.r_[e, link_count + e[shared], flow_rows, flow_rows],
         np.r_[col, col[shared], col, served_col[d]]),
    ), shape=(2 * link_count + n_flows, n_flows + demand_count)).tocsc()
    result = linprog(
        np.r_[np.zeros(n_flows), -np.ones(demand_count)],
        A_ub=capacity, b_ub=np.r_[stored_rate + fresh, stored_rate, np.zeros(n_flows)],
        A_eq=balance, b_eq=np.zeros(balance.shape[0]),
        bounds=np.c_[np.zeros(n_flows + demand_count), requested[active_demands][np.r_[d, np.arange(demand_count)]]],
        method="highs",
    )
    if not result.success:
        raise RuntimeError(f"online-SEKRET failed: {result.message}")
    served[active_demands] = result.x[n_flows:]
    return served, np.bincount(e, weights=result.x[:n_flows], minlength=link_count)


def _online_sekret(scenario, time, choice, requested, stored):
    owner = np.full(len(stored), -1, dtype=int)
    assigned = np.flatnonzero(choice)
    demands = choice[assigned] - 1
    owner[scenario.paths[assigned, demands]] = demands[:, None]
    fresh = np.where(owner >= 0, scenario.capacity[time], 0.0)
    stored_rate = np.where(scenario.link_active[time], stored / scenario.slot_seconds, 0)
    served, flow = _multicommodity_flow(scenario, owner, fresh, stored_rate, requested)
    next_storage = np.maximum(stored + scenario.slot_seconds * (fresh - flow), 0.0)
    return served, next_storage


# Online SCAR-Q, MCR-Q and reward shaping (Algorithms 2–3 and Eq. 14)

def _scarq(scenario, time, feasible, requested, stored):
    choice = np.zeros(scenario.hap_count, dtype=int)
    paths = scenario.paths
    capacity = scenario.capacity[time][paths].min(axis=-1)
    needed = requested * scenario.slot_seconds
    available = stored.copy()
    feasible = feasible & ((capacity >= requested) | (stored[paths].min(axis=-1) >= needed))
    usage = np.bincount(paths[feasible].ravel(), minlength=len(stored))
    contention = usage[paths].sum(axis=-1)
    for d in np.lexsort((-requested, feasible.sum(axis=0))):
        candidates = np.flatnonzero(feasible[:, d])
        for h in candidates[np.argsort(contention[candidates, d], kind="stable")]:
            if choice[h]:
                continue
            edges = paths[h, d]
            if np.all(available[edges] >= needed[d]):
                available[edges] -= needed[d]
                break
            if capacity[h, d] >= requested[d]:
                available[edges] += scenario.capacity[time, edges] * scenario.slot_seconds - needed[d]
                choice[h] = d + 1
                break
    return choice


def _mcrq(feasible, rng):
    choice = np.zeros(feasible.shape[0], dtype=int)
    for d in rng.permutation(np.flatnonzero(feasible.any(axis=0))):
        candidates = np.flatnonzero(feasible[:, d] & (choice == 0))
        if len(candidates):
            choice[rng.choice(candidates)] = d + 1
    return choice


def _reward(requested, served, scarq, mcrq):
    active = requested > 0
    if not active.any():
        return 0.0
    denominator = requested[active] + 1e-8
    ratio = served[active] / denominator
    low = np.minimum(scarq[active], mcrq[active]) / denominator
    high = np.maximum(scarq[active], mcrq[active]) / denominator
    return float(np.select(
        [ratio >= _TRAINING["satisfaction_threshold"], ratio >= high, ratio >= low],
        [1.0, _TRAINING["heuristic_reward"] + (1 - _TRAINING["heuristic_reward"]) * (ratio - high), 0.1 + 0.1 * (ratio - low) / (high - low + 1e-8)],
        default=ratio - low,
    ).mean())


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
        if self.device.type == "cpu" and torch.get_num_threads() > 1:
            torch.set_num_threads(1)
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

    def update(self, rollout, entropy_coef, generator):
        states, masks, actions, logps, values, rewards = (
            torch.as_tensor(np.asarray(column), device=self.device) for column in zip(*rollout)
        )
        logps, values, rewards = (tensor.float() for tensor in (logps, values, rewards))
        advantages = torch.empty_like(rewards)
        # The end of the 24-hour horizon is terminal.
        advantage = next_value = 0.0
        for t in reversed(range(len(rewards))):
            advantage = rewards[t] + _PPO["gamma"] * next_value - values[t] + _PPO["gamma"] * _PPO["gae_lambda"] * advantage
            advantages[t] = advantage
            next_value = values[t]
        returns = advantages + values
        advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)

        self.model.train()
        for _ in range(_PPO["epochs"]):
            shuffled = torch.randperm(len(rewards), generator=generator, device=self.device)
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
                self.optimizer.step()


def _run_episode(agent, scenario, mean_kbps, active, rng, generator=None, references=False):
    rates = generate_demands(scenario.gnodes, scenario.syst, mean_kbps=mean_kbps,
                             seed=int(rng.integers(2**32)) if CONFIG["demand"]["noise_std"] else None)
    requests = np.array([d.K_REQ for d in rates]).T * active
    stored = np.zeros(scenario.capacity.shape[1])
    rollout = []
    reward_total = served_total = peak_storage = scarq_total = mcrq_total = 0.0
    for t, requested in enumerate(requests):
        feasible = scenario.path_active[t] & active
        state = scenario.state(t, stored, requested, active)
        mask = scenario.action_mask(feasible)
        action, logp, value = agent.act(state, mask, generator)
        choice = scenario.selection(action)
        served, next_storage = _online_sekret(scenario, t, choice, requested, stored)
        if references:
            allocations = {tuple(choice): served}

            def baseline_result(selection):
                key = tuple(selection)
                if key not in allocations:
                    allocations[key], _ = _online_sekret(scenario, t, selection, requested, stored)
                return allocations[key]

            scarq = baseline_result(_scarq(scenario, t, feasible, requested, stored))
            mcrq = max((baseline_result(_mcrq(feasible, rng)) for _ in range(3)), key=np.sum)
            reward = _reward(requested, served, scarq, mcrq)
            reward_total += reward
            scarq_total += scarq.sum()
            mcrq_total += mcrq.sum()
            if generator is not None:
                rollout.append((state, mask, action, logp, value, reward))
        stored = next_storage
        served_total += served.sum()
        peak_storage = max(peak_storage, stored.sum())

    return rollout, {
        "reward": float(reward_total),
        "served_keys": float(served_total * scenario.slot_seconds),
        "requested_keys": float(requests.sum() * scenario.slot_seconds),
        "stored_keys": float(stored.sum()),
        "peak_stored_keys": float(peak_storage),
        "scarq_reference_keys": float(scarq_total * scenario.slot_seconds),
        "mcrq_reference_keys": float(mcrq_total * scenario.slot_seconds),
    }


# Training, checkpoints and frozen evaluations

def _write_csv(path, columns, rows, append=False):
    with path.open("a" if append else "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
        if file.tell() == 0:
            writer.writeheader()
        writer.writerows(rows)


def _save_checkpoint(agent, path, episodes, frozen, layout, curriculum):
    payload = {
        "version": CHECKPOINT_VERSION,
        "ppo": dict(_PPO),
        "encoder": agent.encoder.signature(),
        "seed": agent.seed,
        "layout": layout,
        "curriculum": curriculum,
        "model": agent.model.state_dict(),
        "optimizer": agent.optimizer.state_dict(),
        "episodes": episodes,
        "frozen": frozen,
    }
    with NamedTemporaryFile(dir=path.parent, suffix=".pt", delete=False) as file:
        temporary = Path(file.name)
    try:
        torch.save(payload, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _read_checkpoint(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("version") != CHECKPOINT_VERSION:
        raise ValueError(f"Checkpoint {path} uses a different StratoQ state encoder.")
    return checkpoint


def _worker_count(agent, workers):
    if workers is not None:
        return workers
    return min(4, os.cpu_count() or 1) if agent.device.type == "cpu" else 1


def load_stratoq(output_dir=RESULTS_DIR / "stratoq" / "training", *, device=None):
    checkpoint = _read_checkpoint(Path(output_dir) / "checkpoint.pt")
    if not checkpoint["episodes"]:
        raise ValueError("The checkpoint has no completed StratoQ episodes.")
    encoder = _StateEncoder.from_signature(checkpoint["encoder"])
    agent = _PPOAgent(encoder, checkpoint["seed"], device=device,
                      hidden_size=checkpoint.get("ppo", {}).get("hidden_size", 32))
    agent.model.load_state_dict(checkpoint["model"])
    agent.model.eval()
    return agent


def _frozen_rows(agent, scenarios, mean_kbps, episode, seed, workers):
    def evaluate(item):
        (topology, weather), scenario = item
        rng = np.random.default_rng(seed)
        active = np.ones(scenario.demand_count, dtype=bool)
        _, metrics = _run_episode(agent, scenario, mean_kbps, active, rng, references=True)
        return {"episode": episode, "topology": topology, "weather": weather,
                "mean_kbps": mean_kbps, **metrics}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(evaluate, scenarios.items()))


def train_stratoq(training_scenarios, *, evaluation_scenarios=None, episodes=_TRAINING["episodes"], eval_interval=_TRAINING["frozen_interval"],
                  evaluation_mean=_TRAINING["frozen_mean_kbps"], output_dir=RESULTS_DIR / "stratoq" / "training", seed=CONFIG["execution"]["seed"], resume=True,
                  device=None, workers=DEFAULT_WORKERS, curriculum=True):
    """Train across shuffled topology/trajectory combinations, with fixed greedy evaluation.

    Scenarios map (topology, date) to (ground stations, HAPs, links, system, active links).
    The active-link mask is indexed by (link, time slot).
    """
    if episodes < 1 or eval_interval < 1:
        raise ValueError("episodes and eval_interval must be positive.")
    seed, evaluation_mean = int(seed), float(evaluation_mean)
    keys = sorted(training_scenarios)
    if not keys or keys[0][0] != 1:
        raise ValueError("Training scenarios must include Topology 1 to define the state encoder.")
    encoder = _StateEncoder(training_scenarios[keys[0]])
    training = {key: _Scenario(training_scenarios[key], encoder) for key in keys}
    frozen_scenarios = {key: _Scenario(scenario, encoder)
                        for key, scenario in sorted((evaluation_scenarios or {}).items())}
    layout = tuple((key, data.steps, data.slot_seconds) for key, data in training.items())
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "checkpoint.pt"
    episodes_path = output_dir / "episodes.csv"
    frozen_path = output_dir / "frozen.csv"

    agent = _PPOAgent(encoder, seed, device=device)
    episode_rows, frozen_rows = [], []
    if resume and checkpoint_path.is_file():
        checkpoint = _read_checkpoint(checkpoint_path)
        if (checkpoint["encoder"], checkpoint["layout"], checkpoint["seed"]) != (encoder.signature(), layout, seed):
            raise ValueError("The checkpoint uses different training scenarios or seed. Use resume=False to retrain.")
        if checkpoint.get("curriculum", True) != curriculum:
            raise ValueError("The checkpoint uses a different curriculum setting. Use a separate output directory.")
        agent.model.load_state_dict(checkpoint["model"])
        agent.optimizer.load_state_dict(checkpoint["optimizer"])
        episode_rows, frozen_rows = checkpoint["episodes"], checkpoint["frozen"]
    else:
        _save_checkpoint(agent, checkpoint_path, episode_rows, frozen_rows, layout, curriculum)
    recent = deque(maxlen=int(_TRAINING["reward_average_window"]))
    for row in episode_rows:
        recent.append(row["reward"])
        row["mean_reward"] = sum(recent) / len(recent)
    _write_csv(episodes_path, TRAIN_COLUMNS, episode_rows)
    _write_csv(frozen_path, FROZEN_COLUMNS, frozen_rows)
    method = "Curriculum" if curriculum else "No curriculum"
    label = f"[StratoQ training | {method}]"
    if len(episode_rows) >= episodes:
        announce(f"{label} {episodes} episodes already complete")
        agent.model.eval()
        return agent
    budget = "staged demand counts" if curriculum else "all demands from episode 1"
    announce(f"{label} PPO episodes {len(episode_rows) + 1}–{episodes} | "
             f"{len(keys)} topology/trajectory pairs | {budget}")
    if frozen_scenarios:
        datasets = ", ".join(sorted({scenario[1] for scenario in frozen_scenarios}))
        announce(f"[Frozen evaluation | {method}] Measured flight | {datasets} | "
                 f"{len(frozen_scenarios)} cases at {evaluation_mean:g} kbps")
    with tqdm(total=episodes, initial=len(episode_rows), desc=label, unit="episode") as progress:
        for index in range(len(episode_rows), episodes):
            episode = index + 1
            cycle, offset = divmod(index, len(keys))
            order = np.random.default_rng([seed, cycle]).permutation(len(keys))
            topology, date = keys[order[offset]]
            scenario = training[topology, date]
            rng = np.random.default_rng([seed, episode, 1])
            generator = torch.Generator(device=agent.device).manual_seed(seed + episode)
            mean = (_TRAINING["demand_start_kbps"] + _TRAINING["demand_step_kbps"]
                    * rng.integers(_TRAINING["demand_count"]))
            active = np.ones(scenario.demand_count, dtype=bool)
            if episode <= _TRAINING["two_demand_episodes"]:
                count = min(scenario.demand_count, 1 if episode <= _TRAINING["one_demand_episodes"] else int(rng.integers(1, 3)))
                # Draw the same subset in both runs to preserve the demand RNG sequence.
                selected = rng.choice(scenario.demand_count, count, replace=False)
                if curriculum:
                    active[:] = False
                    active[selected] = True
            entropy = max(_PPO["entropy_minimum"], _PPO["entropy_initial"] * _PPO["entropy_decay"] ** index)
            rollout, metrics = _run_episode(agent, scenario, mean, active, rng, generator, references=True)
            agent.update(rollout, entropy, generator)
            agent.model.eval()
            recent.append(metrics["reward"])
            row = {"episode": episode, "topology": topology, "trajectory": date,
                   "mean_kbps": float(mean), "active_demands": int(active.sum()), "entropy_coef": entropy,
                   "mean_reward": sum(recent) / len(recent), **metrics}
            episode_rows.append(row)
            _write_csv(episodes_path, TRAIN_COLUMNS, [row], append=True)
            case = f"T{topology} | {date} | {row['active_demands']} demands"
            scores = f"reward {row['reward']:.2f} | mean {row['mean_reward']:.2f} ({len(recent)} ep)"
            progress.set_postfix_str(f"{case} | {scores}", refresh=False)
            progress.update()

            if episode == 1 or episode % eval_interval == 0 or episode == episodes:
                announce(f"{label} Episode {episode}/{episodes} | {case} | {scores}")
            if frozen_scenarios and (episode == 1 or episode % eval_interval == 0 or episode == episodes):
                announce(f"[Frozen evaluation | {method}] Episode {episode} | Testing frozen policy")
                rows = _frozen_rows(agent, frozen_scenarios, evaluation_mean, episode, seed,
                                    _worker_count(agent, workers))
                frozen_rows.extend(rows)
                _write_csv(frozen_path, FROZEN_COLUMNS, rows, append=True)
                served = sum(row["served_keys"] for row in rows)
                requested = sum(row["requested_keys"] for row in rows)
                fraction = served / requested if requested else 0.0
                mean_reward = sum(row["reward"] for row in rows) / len(rows)
                announce(f"[Frozen evaluation | {method}] Episode {episode} | "
                         f"{fraction:.1%} of requested keys | mean reward {mean_reward:.2f}")
            _save_checkpoint(agent, checkpoint_path, episode_rows, frozen_rows, layout, curriculum)
    agent.model.eval()
    return agent


def _eval_run(agent, key, scenario, mean, seed):
    active = np.ones(scenario.demand_count, dtype=bool)
    _, metrics = _run_episode(agent, scenario, mean, active, np.random.default_rng(seed))
    return {"topology": key[0], "weather": key[1], "algorithm": "stratoq", "mean_kbps": mean,
            "sample": 0, "status": "ok", **metrics}


def evaluate_stratoq(agent, scenarios, demand_means, *, output_dir=RESULTS_DIR / "stratoq" / "evaluation",
                     workers=DEFAULT_WORKERS, seed=CONFIG["execution"]["seed"]):
    """Run the frozen, greedy StratoQ policy on the real flight and save Fig. 11 data."""
    agent.model.eval()
    prepared = {key: _Scenario(scenario, agent.encoder) for key, scenario in sorted(scenarios.items())}
    means = tuple(map(float, demand_means))
    tasks = [(key, scenario, mean) for key, scenario in prepared.items() for mean in means]
    if not tasks:
        raise ValueError("Evaluation requires at least one scenario and mean demand.")
    output = Path(output_dir) / "runs.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    _write_csv(output, EVAL_COLUMNS, ())
    rows = []
    with ThreadPoolExecutor(max_workers=_worker_count(agent, workers)) as pool:
        futures = [pool.submit(_eval_run, agent, key, scenario, mean, seed) for key, scenario, mean in tasks]
        with tqdm(total=len(futures), desc="[Held-out | StratoQ]", unit="case") as bar:
            for future in as_completed(futures):
                row = future.result()
                rows.append({column: row.get(column) for column in EVAL_COLUMNS})
                _write_csv(output, EVAL_COLUMNS, rows[-1:], append=True)
                bar.set_postfix_str(f"T{row['topology']} | {row['weather']} | {row['mean_kbps']:g} kbps",
                                    refresh=False)
                bar.update()
    rows.sort(key=lambda row: (row["topology"], row["weather"], row["mean_kbps"]))
    _write_csv(output, EVAL_COLUMNS, rows)
    return rows
