# StratoQ — Archive-aligned paper experiments

Implementation of *StratoQ: Planning and Dynamic Management of QKD Networks with Stratospheric Balloons*. See [CHANGES.md](CHANGES.md) for the differences and verification limits.

## Training and frozen validation

Open `stratoq_evaluation.ipynb` from the extracted project with your existing StratoQ Python environment. Restart the kernel and run the setup, Figure 10a and Figure 10b cells in order. No configuration edits are needed for the recommended run. If setting up the environment for the first time, see Setup below.

The default experiment trains the curriculum policy for 6,000 episodes and then trains a separate policy for another 6,000 episodes with all demand pairs active from the start. Set `training.run_ablation = false` to skip the second run. Figure 11 uses the last curriculum policy. The slot grid matches the hourly training logs. Results are written to `results_progressive` and older snapshots are preserved in `results`. Use a fresh directory if you change numerical settings. Use `mode = "resume"` to continue interrupted work with matching inputs. Versions 2 and 3 of the old policy format remain readable for inference. Training starts fresh using version 4.

### Progressive curriculum

| Episodes | T1 pairs | T2 pairs | T3 pairs |
|---|---:|---:|---:|
| 1–100 | 1 | 1 | 1 |
| 101–300 | 4–9 | 1–2 | 2–4 |
| 301–600 | 9–15 | 2–3 | 4–6 |
| 601–6,000 | 15 | 3 | 6 |

The three inclusive endpoints are `one_demand_episodes`, `two_demand_episodes` and `curriculum_end`. The second key keeps its original name for compatibility. It controls when the low-contention phase ends. Stage limits are 25% and 60% of each topology's pair count, rounded up. Each episode draws a count uniformly in the inclusive range, then samples distinct pairs. To train one all-pairs policy, set all three endpoints to zero and disable the ablation.

For a short check, choose a fresh `execution.results_dir`, set `episodes = 200`, the three endpoints to 12, 32 and 60, `frozen_interval = 20` and `reward_average_window = 20` in the existing training section. Restart the kernel and run the same three cells.

### Reading the output

Each record identifies the policy that sampled actions, the scenario, active pairs, nominal rate, slot grid, raw mean score and any PPO update that followed. With hourly slots, four episodes provide 96 transitions. Four passes with minibatches of 32 produce 12 optimizer steps per update. The first update follows episode 4. Episodes 0 and 1 therefore evaluate the same initial policy. GAE is reset at each episode boundary. Pending rollouts survive interruptions and a final partial group is updated at the end.

PPO uses a hidden width of 64, learning rate 0.0001, ratio clipping of 0.15 and gradient norm clipping of 0.5. Actions are sampled from the masked policy in training and chosen greedily during validation. The entropy coefficient decays by a factor of 0.9995 per episode from 0.015 to a floor of 0.002. The coefficient at the update episode applies to that entire group.

| Field | Meaning |
|---|---|
| `served_pct` | 100 times the total served bits divided by total requested bits. Undefined with zero requests. |
| `win_slots`, `tie_slots`, `loss_slots` | W/T/L counts against the stronger reference per slot, with the same starting key inventory. Empty slots are excluded. Served fractions within 1e−9 count as tied. |
| `policy_entropy` | Joint action entropy in nats before the update, averaged across all collected transitions. Blank on collection-only episodes. The number of feasible actions also affects this metric. |
| `entropy_coef` | Scheduled exploration coefficient, distinct from the measured entropy. |
| `reward` | Undiscounted sum of the scaled rewards for this episode. |
| `mean_slot_reward` | Episode total divided by the actual number of slots. Each slot has less weight on a finer grid. |
| `raw_mean_slot_reward` | Mean of the original, unscaled slot scores. Equals the episode total divided by the reward scale. |
| `rolling_mean_total_reward` | Mean episode total over the latest `training.reward_average_window` episodes including this one. Uses all available episodes during warm-up. |
| `policy_before`, `policy_after`, `optimizer_steps` | Policy versions on either side of training and the number of actual optimizer steps. Equal versions indicate collection only. |
| `update_first_episode`, `update_last_episode` | Inclusive range used in this update, blank on collection-only episodes. |

Compare **served percentages** on the same frozen cases across reward versions. Slot wins show how often a decision beats the better reference given the policy's current inventory. To compare independently evolving key pools, use the full Figure 11 evaluation.

### Reward units

Let ρ be StratoQ's served fraction in a slot, and let L and H be the weaker and stronger of the SCAR-Q and MCR-Q reference fractions for that same slot and starting inventory. MCR-Q uses the best of `training.mcr_reference_samples` draws. The denominator is the sum of requested rates plus `reward_epsilon` for each positive request. A slot with no requests contributes zero.

```text
delta = ρ − H
win = max(0, delta)
raw_t = delta + reward_win_bonus × win × (1 − win) − reward_loss_penalty × max(0, L − ρ)
PPO reward_t = episode_reward_scale × raw_t / N
episode total = episode_reward_scale × mean(raw_t)
```

A positive slot score beats both references. Matching the stronger reference yields zero, and falling below both incurs an extra penalty. A zero episode total can also arise from offsetting gains and losses. The default bonus of 1 doubles the marginal incentive for small positive gains. A lead of 0.01 yields 0.0199. The extra loss penalty is 0.5. With scale 100 the theoretical bounds are −150 and +100. To reproduce the previous reward formula, set `reward_win_bonus = 0.0` and `reward_loss_penalty = 1.0`. The achievable upper bound depends on the reference performance. This score measures relative performance and is distinct from percent served.

The scale is applied before advantage estimation, equally for training and validation. All N slots have the same duration, so their weights sum to one even for a shortened run. A constant raw score of −0.1 yields −10 for 1440, 144 or 48 slots. Changing the grid still changes decisions, QKP dynamics, sampled trajectories, per-step discounting and optimizer step counts. The default `gamma` and `gae_lambda` remain per decision. The normalization only fixes the scale of the undiscounted episode total.

### What stays fixed

- **Training** uses the five ERA5 wind dates in `mobility.training_dates`, clear sky and the configured network topologies. Each 15-episode cycle shuffles the 15 date/topology combinations with the default setup. Nominal demand is sampled uniformly from 71 values between 0.01 and 14.01 kb/s in increments of 0.2. Both training runs share the same shuffled schedule and nominal rates.
- **Frozen validation** uses `mobility.flight_trace` (`dataset/balloon_sim_data.csv`) through the Stratotegic loader, sampled at the same slot boundaries and shifted to each HAP start. The training pipeline rejects an identical sampled HAP track shared across the two sets. Every selected topology is crossed with every `training.frozen_weather` entry. The default three cases use clear sky and all 15, 3 and 6 pairs for T1, T2 and T3. T3 also applies the 80° zenith mask and seeded 5% outage probability. The nominal demand of 7.01 kb/s per pair is adjusted for distance and time of day with zero noise by default. The validation seed is 42 even if the training seed changes. Set `training.frozen_seed = -1` to follow `execution.seed`.
- Each case starts with empty key pools. Greedy actions use the current policy without gradient updates. The initial evaluation at episode 0 is optional. Further evaluations follow episode 1, multiples of `frozen_interval` and the last episode, with duplicates suppressed. A partially completed evaluation resumes only missing cases at that checkpoint. The old message “0/3 cases reused” meant all three needed computation for that checkpoint.
- Training cases change in difficulty. For progress, compare the frozen pooled percentage and each topology over time. The summary divides combined served bits by combined requested bits. Mean episode total weights each case equally. Changes in service are measured in percentage points against the previous evaluation. The best recorded percentage is informational. Figure 11 still loads the last policy. Figure 11 uses the same flight trace, so tuning on these validation scores leaves no independent flight-level test on that trace.

### Files and controls

Under the active training run, `stratoq/training/` contains `episodes.csv`, `frozen.csv`, `frozen_summary.csv` and `checkpoint.pt`. The optional ablation uses `stratoq/training_no_curriculum/`. During a run, look under `results_progressive/training/in-progress/`. Completed runs move to `results_progressive/training/completed/<id>/`. The figures directory contains the smoothed training reward curve and `frozen_validation.pdf` with unsmoothed service and reward by checkpoint.

Use `training.log_interval` for the print frequency, `training.print_frozen_cases` for case detail and `training.reward_average_window` for smoothing. CSVs always retain every episode and case. The `[training]` and `[ppo]` sections control curriculum, evaluation, state normalization, reward, updates, model width, learning rate, entropy, minibatches and discounting. Shared scenario settings live under `[execution]`, `[network]`, `[mobility]`, `[demand]` and `[offline]`. Restart the kernel after editing the configuration.

## Setup

Use Python 3.12. Launch Jupyter from this project directory, with a working Gurobi license and the LOWTRAN extension. The default backend is Gurobi. The CPLEX option requires CPLEX and DOcplex.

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

Building LOWTRAN requires a C compiler and GNU Fortran. The original bundled channel source and ERA5 subsets are included; the supplied Mac build and previous results are retained in this recovery distribution. Rebuild LOWTRAN on other platforms.

## Configuration and initial verification

Edit `config.toml`, then restart the kernel. The simulation flags decide which notebook stages run. The default slot lasts 3,600 seconds (24 slots per day).

The reference stage uses **one setting**, `offline.relax`. Its default is true to match Archive's plotted relaxed reference, not a certified MILP optimum.

| Setting | Default | Purpose |
|---|---:|---|
| `offline.relax` | true | Continuous Archive relaxation; false selects binary MILP. |
| `offline.solver_workers` | 1 | Independent simultaneous offline models. |
| `offline.solver_threads` | 10 | Threads per MILP, as in Archive. |
| `offline.lp_threads` | 0 | Automatic Gurobi threads for LPs. |
| `offline.lp_method` | 2 | Barrier for the relaxed LP. |
| `offline.lp_presolve` | 2 | Aggressive presolve for the relaxed LP. |
| `offline.lp_time_limit_seconds` | 600 | Fixed-path and relaxed LP time limit in seconds. |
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

A time-limited MILP **with an incumbent** is retained as a time-limited feasible solution, not certified optimal. Relaxed LP results must have status `optimal` to be accepted. Reference solves (SEKRET and its relaxation) run serially in one solver process; the existing Gurobi thread settings are unchanged. SCAR-Q and MCR-Q retain their original failure and parallelization behavior.

### Evaluation recovery (all Figure 11 algorithms)

Set these parameters under `[offline]` in `config.toml`, then restart the kernel before running any evaluation cell. Alternatively, pass `failure_mode` and `retry_slot_minutes` directly to the simulation function.

```toml
failure_mode = "interpolate"  # stop, skip, interpolate, larger_slots
retry_slot_minutes = [10, 15, 20, 30, 40, 60, 90, 120, 180, 240]
```

- `interpolate` (default): finish the original sweep, then linearly estimate served bits for missing demand levels from the nearest accepted same-topology, same-weather, same-slot solutions on each side. Time-limited incumbents are not used as interpolation anchors. No extrapolation or invented QKP, bound or gap. Unbracketed failures stay skipped.
- `larger_slots`: on an unsuccessful base solve, try the configured larger durations in ascending order until one is accepted or the list is exhausted. Only exact divisors of the same simulated horizon are used. Geometry, capacities, demands and active masks are rebuilt at each duration and cached by scenario. Those results are not same-slot optima or bounds.
- `skip`: finish the sweep without filling missing values.
- `stop`: retain the old behavior, stopping at the failed case. Resume in stop mode to retry it; switch recovery mode to process it without repeating previously recorded attempts.

For relaxed and fixed-path LPs keep a positive `lp_time_limit_seconds` to limit individual solves. StratoQ uses the same value as a wall-clock budget for one full frozen-policy evaluation case, passing the remaining budget to each online LP. Training is unchanged. A larger-slot StratoQ retry evaluates the same frozen policy with a different decision frequency; it does not retrain the policy. Licensing errors, invalid inputs, programming exceptions and user interrupts are not silently treated as optimization failures.

The notebook prints the progress of every base solve and retry, then a status-count table and the identities of failed/recovered cases. In each algorithm’s evaluation folder (the existing log filenames are retained for compatibility):

| File | Contents |
|---|---|
| `runs.csv` | Original-grid genuine results and missing-value placeholders; never interpolated or coarse values |
| `reference_attempts.csv` | Active atomic journal of base and coarse solver attempts, including solver names, failed statuses, objectives and diagnostics |
| `reference_superseded.csv` | Historical attempts replaced by a newly computed result (when applicable) |
| `reference_report.csv` | Full case table, recovery outcome, base/actual slot, actual requested/served bits and interpolation neighbors |
| `reference_report.log` | Summary and complete tab-separated case table |

The individual and combined evaluation plots retain gaps in every actual algorithm series and mark any filled weather-average points separately, using the corresponding algorithm color and a distinct interpolation or mixed-slot marker. Neither kind of marker is a certified same-grid bound. Report these estimates or changed discretizations explicitly in the paper.

The supplied archive has a five-minute relaxed checkpoint and complete 20-minute relaxed, SCAR-Q and MCR-Q snapshots. Their original fingerprints were verified against the previous project's source and their run metadata migrated; the original CSV data and input receipts are unchanged. Resume requires matching numerical settings and hashes, including the full ordered grid. Derived interpolated estimates are regenerated after updates.

The default results root is `results_progressive`. Under each stage:

- `resume`: continue matching in-progress results or update a copy of a completed matching evaluation snapshot (default). Other stages reuse matching completed snapshots.
- `redo`: start that stage over; retain older completed snapshots.
- `read`: read the latest completed stage without solving.
- `skip`: omit the stage.

Interrupted edits live under `in-progress/`; each successfully saved range or full-grid sweep is published under `completed/<id>/`. Each attempt group is committed atomically for every evaluation. Parallel base cases for SCAR-Q and MCR-Q use the existing solver_workers setting; larger-slot recovery runs and frozen StratoQ evaluation are serial. Recovery mode controls whether a failed case is retried, skipped or estimated. Incompatible configurations or inputs are not merged. Use a fresh root or redo if changing numerical settings. Relaxed and integer reference stages have distinct result directories. The comparison uses the current reference mode by default and checks actual input identity; pass explicit actual stage names to compare other saved results.

Run the small tests with `python -m unittest discover -s tests -v`. Licensed tests need Gurobi or CPLEX/DOcplex; online LP tests also need PyTorch. Full-day numerical reproduction, real multiprocessing and policy training need verification on your machine.


### Shared recovery options

```python
show_saved_runs(run_stratoq_evaluation(
    "mcrq", solver="gurobi", failure_mode="interpolate",
    case_range=(301, 350), overwrite=False,
))
show_saved_runs(run_stratoq_evaluation(
    "scarq", solver="cplex", failure_mode="larger_slots",
    retry_slot_minutes=[10, 15, 20, 30], case_range=(301, 350),
))
show_saved_runs(run_stratoq_evaluation(
    "stratoq", solver="gurobi", failure_mode="skip",
    case_range=(301, 350), overwrite=True,
))
```

For MCR-Q, all configured samples must succeed for the case to count as solved.
A failed/partial sample group remains in the attempt journal; the original grid
contains missing placeholders for the entire group. Interpolation fills only the
case-average served keys in the report, never individual samples, QKP or bounds.
A retry reruns the complete sample group using the original seeded RNG.
Successful existing sample groups are reused unchanged.

### Previous results

The bundled historical evaluation snapshots are preserved in `results`. Keep those separate from new runs. The legacy migration utility predates the normalized training format and cannot convert policy checkpoints.

## Gurobi / CPLEX and inclusive case ranges

The default solver is set under `[offline]`:

```toml
solver = "gurobi"  # or "cplex"
```

The simulation-function argument overrides this default. CPLEX requires both the
IBM `cplex` Python API (with your academic license configured) and `docplex`.
Keep Gurobi installed for Gurobi runs; CPLEX is optional. For your existing
academic installation, verify with `python cplex_test.py` and install DOcplex if
needed (`python -m pip install docplex`). Do not replace a working licensed CPLEX
installation merely to install this project.

### Examples

```python
# Complete the current five-minute relaxed evaluation using CPLEX.
# Already valid Gurobi results are reused; unresolved cases can use CPLEX.
show_saved_runs(run_stratoq_evaluation("optimal", solver="cplex"))

# Fill missing/failed cases 590 through 610, including both endpoints.
show_saved_runs(run_stratoq_evaluation(
    "optimal", solver="cplex", case_range=(590, 610), overwrite=False,
    mode="resume",
))

# Recompute every case in that range, including successful old cases.
show_saved_runs(run_stratoq_evaluation(
    "optimal", solver="cplex", case_range=(590, 610), overwrite=True,
    mode="resume",
))
```

The same arguments work for `scarq`, `mcrq`, and `stratoq` evaluations.
Case numbers are 1-based in the original full-grid order: **weather, then
topology, then mean demand**. Each MCR-Q case includes all its samples. Do not
slice `mean_demands`, `topologies` or `weather` to select a range of an existing
sweep: doing so changes its input identity. `case_range=None` selects all
cases; `overwrite=False` preserves previously accepted results. An explicit
range retries previously unsuccessful cases; a different solver
can also retry failures during a full resume. Using `overwrite=True` with
no range recomputes the entire grid. Range edits require `mode="resume"`,
not `redo`. After interruption of an overwrite, repeat the same call
(including solver, range, and overwrite flag) to finish the pending request.
Each replacement is committed atomically, and earlier published snapshots
are never edited in place. Untested cases are reported as `not_run` rather
than approximated; figures and comparison require the full grid.

For the existing 20-minute snapshots, set `network.slot_seconds = 1200` in
`config.toml` and restart the kernel. Use the archived stage name and, if
desired, its matching capacity cache:

```python
show_saved_runs(run_stratoq_evaluation(
    "optimal", solver="cplex", case_range=(590, 610), overwrite=True,
    result_name="relaxed_20min",
    channel_cache="results/evaluation_channels_20min",
))
```

The renamed SCAR-Q and MCR-Q snapshots are `scarq_20min` and `mcrq_20min`.
To compare these named stages, with all grids completed:

```python
run_stratoq_comparison(
    algorithms=["relaxed", "scarq", "mcrq"],
    result_names={"relaxed": "relaxed_20min",
                  "scarq": "scarq_20min",
                  "mcrq": "mcrq_20min"},
)
```

Each result row records `case_index` and `solver`. Original legacy rows
are recognized as Gurobi results and labelled on their next update.
Interpolation is always separate from original-grid results. Different
solver backends can have different optimal routing/storage allocations when
the served-keys objective has multiple optima; a time-limited incumbent
can also differ even with the same gap and time limits.

### Separate formulations

| Optimization | Gurobi | CPLEX |
|---|---|---|
| Offline SEKRET, fixed-Z SCAR-Q / MCR-Q, relaxation | `problems/offline.py` | `problems/offline_cplex.py` |
| One-slot SEKRET (training and fixed-policy evaluation) | `problems/online.py` | `problems/online_cplex.py` |
| Fixed-path QKP | `problems/offline.py` | `problems/offline_cplex.py` |
| Flight planning | `problems/planning.py` | `problems/planning_cplex.py` |

The same `solver=` argument can be passed to `run_stratoq_training`,
`run_qkp_studies`, and `run_flight_planning`. Training is sequential and
does not support arbitrary episode-range replacement; training with another
solver requires its own compatible training checkpoint.

CPLEX uses the common time limits, relative gap, thread counts, objective
priorities and bounds. Gurobi's LP barrier method maps to CPLEX barrier;
disabled crossover maps to CPLEX's nonbasic solution type. Presolve on/off
maps to CPLEX's corresponding switch. MIP emphasis and the start from
SCAR-Q are retained. The heuristic time fraction, aggressive presolve and
cut aggressiveness are solver-specific and have no exact numerical
equivalents; CPLEX automatic controls are retained, with disabling
heuristics/cuts honored when explicitly requested. CPLEX solution polishing
uses the configured improve-start time. Planning uses explicit displacement
variables to express the identical second-order cones. No changes are
made to the mathematical service objective, original demand/capacity
inputs, or Gurobi solver settings.

The regression tests compare the actually constructed offline variable
bounds, objectives and linear-constraint coefficients across backends
for fixed-Z, relaxed and MILP models with and without QKP. Run the
license-dependent tiny CPLEX tests on the machine with your CPLEX
installation before launching the full experiments:

```bash
python -m unittest discover -s tests -p 'test_cplex_solves.py' -v
```
