"""Offline SCAR-Q and MCR-Q service traces for heuristic-guided rewards."""
from hashlib import sha256
from random import Random

import numpy as np

from problems.offline import offline_scarq_policy, offline_mcrq_policy
from runs import announce, atomic_output


def input_digest(scenario_hash, rates):
    """Same as jobs.evaluation_input for unmasked cases. Rates are time × pair."""
    h = sha256(scenario_hash.encode())
    h.update(np.asarray(rates.T, dtype="<f8").tobytes())
    return h.hexdigest()


def _validate(trace, requested, label):
    if (trace.shape != requested.shape or not np.isfinite(trace).all()
            or np.any(trace < -1e-5) or np.any(trace > requested + 1e-5)):
        raise ValueError(f"Invalid {label} service trace. Check the LP and episode inputs.")
    return np.clip(trace, 0., requested)


def offline_traces(scenario, demands, active, requests, seed, samples, solver, cache_dir=None):
    """Compute or retrieve fixed schedules before the first policy decision.

    Each LP starts empty. The RNG follows jobs.offline_case, independent of PPO.
    Only time × demand served rates leave the solver. No pool is shared.
    """
    if type(samples) is not int or samples < 1:
        raise ValueError("MCR-Q needs at least one complete sample.")
    gs, haps, links, syst, link_active = scenario.raw
    if [(d.n1.tag, d.n2.tag) for d in demands] != [
            (gs[i].tag, gs[j].tag) for i, j in zip(scenario.demand_src, scenario.demand_dst)]:
        raise ValueError("Demand order differs from the policy's ground-station pairs.")
    mask = np.broadcast_to(active[:, None], requests.T.shape)
    digest = input_digest(scenario.scenario_hash, requests)
    key = sha256(f"v1:{solver}:{seed}:{samples}:{digest}".encode() + mask.tobytes()).hexdigest()
    path = cache_dir / (key + ".npz") if cache_dir is not None else None
    if path is not None and path.exists():
        with np.load(path, allow_pickle=False) as saved:
            if saved["key"].item() != key:
                raise ValueError(f"Reference cache key mismatch in {path}")
            return (_validate(saved["scarq"], requests, "SCAR-Q"),
                    _validate(saved["mcrq"], requests, "MCR-Q"), True)

    if cache_dir is not None:
        announce(f"[Offline references] Solving SCAR-Q and {samples} MCR-Q schedule(s) | "
                 f"{len(syst.T)} slots | {int(active.sum())} active pairs | {solver} | case {key[:10]}")
    args = (gs, haps, links, demands, syst, mask, np.asarray(link_active, dtype=bool))

    def solve(policy, label, **options):
        solution, total, _, _, meta = policy(*args, f_qkp=True, solver=solver,
                                            collect_solution=False, collect_service=True, **options)
        if meta["status"] != "optimal" or solution is None or total is None:
            raise RuntimeError(f"{label} offline reference failed ({meta['status']}). "
                               f"Training stopped before sampling. {meta.get('solver_message', '')}")
        trace = np.array([[solution["r_h"][d, t] for d in range(len(demands))]
                          for t in syst.T], dtype=float)
        if not np.isclose(trace.sum() * syst.THETA, total, rtol=1e-9, atol=1e-4):
            raise ValueError(f"{label} slot service and total bits disagree.")
        return _validate(trace, requests, label)

    scar = solve(offline_scarq_policy, "SCAR-Q")
    rng = Random(int(seed))
    mcr = np.zeros_like(scar)
    for sample in range(samples):
        mcr += solve(offline_mcrq_policy, f"MCR-Q {sample + 1}/{samples}", rng=rng)
    mcr /= samples
    if path is not None:
        with atomic_output(path) as output:
            np.savez_compressed(output, key=key, scarq=scar, mcrq=mcr)
    return scar, mcr, False
