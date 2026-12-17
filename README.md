# StratoQ — Archive-aligned paper experiments

Implementation of *StratoQ: Planning and Dynamic Management of QKD Networks with Stratospheric Balloons*. See [CHANGES.md](CHANGES.md) for the differences and verification limits.

## Setup

Use Python 3.12. Launch Jupyter from this project directory, with a working Gurobi license and the LOWTRAN extension. All allocation optimization uses Gurobi; NumPy and SciPy are used for numerical/channel computations and scikit-learn for the planning K-means heuristic.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
(
  cd balloon_qnet/balloon_qnet/lowtran_piccia
  FFLAGS=-std=legacy python -m numpy.f2py -c --backend meson -m lowtran7 fortran/lowtran7.f
)
jupyter lab
```

Building LOWTRAN requires a C compiler and GNU Fortran. The original bundled channel source and ERA5 subsets are included; stale results and platform-specific binaries are not.

## Configuration and initial verification

Edit `config.toml`, then restart the kernel. The simulation flags decide which notebook stages run. This version starts with your reported 1800-second settings (48 slots/day), not the paper's 300-second setting (288 slots/day).

The reference stage uses **one setting**, `offline.relax`. Its default is true to match Archive's plotted relaxed reference, not a certified MILP optimum.

| Setting | Default | Purpose |
|---|---:|---|
| `offline.relax` | true | Continuous Archive relaxation; false selects binary MILP. |
| `offline.solver_workers` | 1 | Independent simultaneous offline models. |
| `offline.solver_threads` | 8 | Threads per MILP, as in Archive. |
| `offline.lp_threads` | 0 | Automatic Gurobi threads for LPs. |
| `offline.lp_method` | 2 | Barrier for the relaxed LP. |
| `offline.lp_presolve` | 2 | Aggressive presolve for the relaxed LP. |
| `offline.lp_time_limit_seconds` | 0 | Unlimited LP solve time, as in Archive. |
| `offline.time_limit_seconds` | 120 | MILP time limit only. |
| `offline.mip_gap` | 0.01 | MILP relative gap target; 0 requests exact certification. |
| `offline.mip_start` | true | Optional feasible fresh-key SCAR-Q starting solution. False reproduces Archive's cold-start approach. |
| `offline.solver_log` | false | Set true to inspect the native solver log and model statistics. |

Before launching all 720 cases, set `offline.solver_log = true` and run only this notebook cell:

```python
from experiments import run_stratoq_evaluation, show_saved_runs

show_saved_runs(run_stratoq_evaluation(
    "optimal",
    topologies=(1,), weather=("Clear Sky",),
    mean_demands=(0.01,),
    root="results_debug",
))
```

This uses the first reported failing scenario (48 slots at the current settings). Start with `relax=true`, then repeat with `relax=false` after restarting the kernel. The actual solved modes are logged and saved separately. If the latter times out, check the native Gurobi log for the MIP start, presolve, solution count, incumbent and bound. Increasing the time limit may help, but cannot guarantee convergence.

Then test SCAR-Q/MCR-Q with the same input grid and compare requested keys, input hashes and objective values. A certified integer optimum should dominate all feasible fixed-activation solutions; the relaxed bound should be at least as high as that integer optimum (allowing numerical tolerance). Do not compare raw old and new results unless topology, weather, time grid, channels and actual demand arrays match. To reproduce the paper's time grid, restore `network.slot_seconds = 300`. Train a new policy for the selected horizon.

## Notebooks

| Notebook | Experiments |
|---|---|
| `hap-qkd-skr-calc.ipynb` | Figs. 2–3: FSO/fiber SKR and trajectory; optional flight test. |
| `hap-qkd-planning.ipynb` | Fig. 4: flight planning. |
| `hap-qkd-qkptimeslot.ipynb` | Figs. 7–9: demand, angular drift and QKP. |
| `stratoq_evaluation.ipynb` | Figs. 10–11: training, SEKRET, SCAR-Q, MCR-Q, StratoQ and comparison. |

## Where to read the implementation

| File | Responsibility |
|---|---|
| `config.toml`, `config.py` | Configuration and loading. |
| `data.py`, `demands.py` | Network objects and common deterministic demand generation. |
| `setup.py` | Scenario construction. |
| `mobility.py`, `channel.py` | Flight geometry, corrected pointing drift, weather, and SKR. |
| `problems/offline.py` | Direct `offline()` formulation with MILP, relaxed or fixed Z; SCAR-Q and MCR-Q scheduling; QKP study LP. |
| `problems/online.py` | Online Gurobi LP, state/action, reward, PPO and training. |
| `problems/planning.py` | Placement models and heuristics. |
| `qkp.py` | QKP/slot-size experiment. |
| `jobs.py` | Independent job loops, progress and case checkpointing. |
| `runs.py` | Atomic persistence, run identity and resume. |
| `experiments.py`, `plot.py`, `libraries.py` | Notebook stages and plots. |

The offline model uses explicit Gurobi dictionaries `r_1, r_2, r_h, a, z, u, o` and Archive's cumulative QKP constraints, not recursive inventory variables. Read it top to bottom. Passing a fixed `Z` uses the same formulation for SCAR-Q/MCR-Q, without introducing a different optimizer. The relaxed reference omits MTZ and demand/link coordination as in Archive. It is not an integer-feasible schedule.

Online policy, channel/drift and common demand corrections from the previous revision are retained. Training and held-out testing use the same policy representation; evaluation does not update the policy.

## Progress, failures and resume

Each case prints one line with percentage, topology, weather/date, demand rate, number of demands, slots, served/requested keys, final QKP, sample count, elapsed time, status and solver diagnostics. The MILP reports its bound and gap when available. MCR-Q reports mean service plus the sample range and retains every sample in CSV.

A time-limited MILP **with an incumbent** is retained as a time-limited feasible solution, not certified optimal. A solve without an incumbent (or failed LP) stops the sweep, writes `failed_case.csv`, and is not marked complete. Turn on `offline.solver_log` and restart to retry the case. Logging alone does not invalidate interrupted results. Offline model concurrency is independent of `execution.workers`, which controls other case/channel jobs.

The default results root is `results_revised` to avoid accidentally reusing old solver results. Under each stage:

- `resume`: continue matching in-progress results or reuse a completed matching snapshot (default).
- `redo`: start that stage over; retain older completed snapshots.
- `read`: read the latest completed stage without solving.
- `skip`: omit the stage.

Partial results live under `in-progress/` and complete runs under `completed/<id>/`. A complete case is committed atomically; a failed case is retried next time. Incompatible configurations or inputs are not merged. Use a fresh root or redo if changing numerical settings. Relaxed and integer reference stages have distinct result directories. The comparison uses the current reference mode by default and checks actual input identity; pass explicit actual stage names to compare other saved results.

Run the small tests with `python -m unittest discover -s tests -v`. Licensed tests need Gurobi; online LP tests also need PyTorch. Full-day numerical reproduction, real multiprocessing and policy training need verification on your machine.
