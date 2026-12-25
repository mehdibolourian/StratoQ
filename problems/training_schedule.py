"""Deterministic episode sampling, PPO step size and continuation checks."""

import json
import math

import numpy as np


def scenario_order(keys, training):
    """Repeat each trajectory and weather combination according to the topology weight."""
    weights = training["topology_weights"]
    start = training["weight_start_episode"]
    if type(start) is not int or start < 1:
        raise ValueError("weight_start_episode must be a positive integer.")
    if any(type(weights.get(str(t))) is not int or weights[str(t)] < 1 for t, *_ in keys):
        raise ValueError("Provide a positive integer weight for each training topology.")
    if keys and len(keys[0]) == 3:
        grid = {key[1:] for key in keys}
        if len(keys) != len(grid) * len({key[0] for key in keys}):
            raise ValueError("Each topology needs the same trajectory and weather combinations.")
    return [key for key in keys for _ in range(weights[str(key[0])])]


def scenario_for_episode(keys, weighted, start, seed, episode):
    # Preserve the original sequence throughout a uniform-sampling control run.
    if episode >= start and weighted != keys:
        keys, index = weighted, episode - start
        if len(keys[0]) == 3:
            # One shuffled column group per topology, one row per exposure block.
            cycle, offset = divmod(index, len(keys))
            rng = np.random.default_rng([seed, cycle])
            groups = {}
            for i, key in enumerate(keys):
                groups.setdefault(key[0], []).append(i)
            pairs = len({key[1:] for key in keys})
            blocks = np.column_stack([rng.permutation(group).reshape(pairs, -1)
                                      for group in groups.values()])
            return keys[rng.permuted(blocks, axis=1).flat[offset]]
    else:
        index = episode - 1
    cycle, offset = divmod(index, len(keys))
    order = np.random.default_rng([seed, cycle]).permutation(len(keys))
    return keys[order[offset]]


def learning_rate(episode, ppo):
    start, end = ppo["lr_decay_start"], ppo["lr_decay_end"]
    initial, final = ppo["learning_rate"], ppo["final_learning_rate"]
    if type(start) is not int or type(end) is not int or not 0 <= start < end:
        raise ValueError("Require integer episodes 0 <= lr_decay_start < lr_decay_end.")
    if not math.isfinite(initial) or not 0 < final <= initial:
        raise ValueError("Require 0 < final_learning_rate <= learning_rate, both finite.")
    if episode <= start:
        return initial
    if episode >= end:
        return final
    return initial + (final - initial) * (episode - start) / (end - start)


def check_parent(receipt, inputs, schema):
    """Extend a compatible completed run. Ordinary resume still checks every field."""
    if receipt["schema"] != schema:
        raise ValueError("Incompatible training receipt version.")
    previous = receipt["inputs"]
    count = previous["episodes"]
    if count >= inputs["episodes"] or count % inputs["ppo"]["update_every_episodes"]:
        raise ValueError("Extend a shorter completed run ending on a PPO update boundary.")
    old, new = json.loads(json.dumps([previous, inputs]))
    for settings in (old, new):
        settings.pop("parent_sha256", None)
        del settings["episodes"]
        for key in ("episodes", "weight_start_episode", "topology_weights"):
            settings["training"].pop(key, None)
        for key in ("lr_decay_start", "lr_decay_end", "final_learning_rate"):
            settings["ppo"].pop(key, None)
    if old != new:
        changed = sorted(k for k in old.keys() | new.keys() if old.get(k) != new.get(k))
        raise ValueError(f"Incompatible parent training inputs: {', '.join(changed)}. "
                         "Check the original settings and numerical environment. For a fresh model, "
                         "set execution.continue_from to an empty string and choose a new training_stage.")
    return count
