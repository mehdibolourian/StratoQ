# StratoQ · Hourly weather experiment

## Run the experiment

1. Back up any local changes to the files listed in `CHANGES.md`. The update archive extracts into the existing tuned project next to `config.toml`. It replaces that configuration and the evaluation notebook. It leaves the installed LOWTRAN extension, datasets and result directories alone. For the full source archive, follow Setup below.
2. Start Jupyter in the project root, open `stratoq_evaluation.ipynb` and restart the **hap-qkd** kernel. Run All generates trajectories, trains and displays validation tables. The measured-flight evaluation and baseline solves are opt-in.
3. Keep `mode = "resume"` and `continue_from = ""`. This experiment starts at episode 1 in `results_weather_30k/training_weather_h128_30k`. After an interruption rerun the same cells with unchanged inputs. The latest training checkpoint includes Adam state and pending rollouts. Previously completed runs remain in their own results folders.
4. For the final test, set `run_inference = True` in section 4 and run that cell. The policy uses greedy masked actions. The default checkpoint is the one selected on simulated validation data.
5. In section 5, set `baseline_root = Path("results_alpha")` and `compare = True` to compare with compatible saved hourly baselines. When starting without those results, leave the new root selected and set `compute_baselines = True` to solve them first. The comparison checks the input hashes, actual demands and grids.

## Training inputs

Each 24-hour episode has 24 one-hour decisions. Each of the five station-keeping traces is paired with **Clear Sky**, **Clear Sky Windy**, **2025-01-20**, **2025-04-05** and **2025-07-10**. Wind dates govern the simulated motion. Surface dates govern optical weather at the ground stations. They are crossed independently, so the combinations need not represent simultaneous historical conditions. The measured flight is reserved for the final evaluation. This split tests transfer to a different trajectory under familiar weather.

Both training and final evaluation call `setup._channel` and `channel.populate_key_rates` with their respective link geometry. No precomputed measured-flight rates enter training. Each trajectory and weather combination has its own link capacities and cache. The active mask for a given simulated trajectory and topology is held fixed across weather conditions. The policy observes weather through capacity. The state has no date or weather label.

| Topology | Per 8 episodes | Per weather | Per wind date and weather | Total |
|---|---:|---:|---:|---:|
| T1 | 6 | 4,500 | 900 | 22,500 |
| T2 | 1 | 750 | 150 | 3,750 |
| T3 | 1 | 750 | 150 | 3,750 |

Each 200-episode cycle covers all 75 combinations with the configured weights. Sampling is reproducible from the seed and episode number. The nominal mean is drawn uniformly over 95 values from 0.01 through 23.51 kb/s in 0.25 kb/s increments. The earlier upper limit of 14.01 excluded the high-demand part of the evaluation. The demand generator, time profile and spatial scaling are unchanged.

## Validation and inference

The validation trajectory uses the existing station-keeping algorithm on the May 5 wind field from a separate reference position (278.69° E, 48.77° N, 20.6 km). The wind date is shared. The resulting track is checked against training and saved as `validation_trajectory.npz`. The measured flight has no role in checkpoint selection.

At episodes 0, 1, every 200 and the last episode, the frozen policy runs on 3 topologies × 5 weather conditions × 4 nominal means (3.01, 7.01, 12.01 and 20.01 kb/s). There are 60 cases per check and 9,120 validation rollouts in the full run. These use greedy actions and never enter PPO. Episodes 0 and 1 use the same initial weights. The first PPO update occurs after episode 8.

The selection criterion is **total served bits divided by total requested bits** over all 60 cases. Cases requesting more bits contribute more. A tie favors the earlier episode. The retained files in the training run's `stratoq/training/` folder are:

| File | Use |
|---|---|
| `episodes.csv` | Training curve, wind date in `trajectory`, channel condition in `weather`, demand and update information |
| `frozen.csv`, `frozen_summary.csv` | Per-case and pooled validation results |
| `checkpoint.pt` | Latest state for resume or `checkpoint="latest"` |
| `best.pt` | Best validation episode for default inference |
| `top/ep_NNNNNN.pt` | Five leading episodes, selectable with an integer `checkpoint` |
| `slots/` | Per-slot service, references and rewards, with distinct files for each validation demand |

The PPO network has width 128. Each 8-episode batch contains 192 transitions. Four epochs with minibatches of 64 give 12 optimizer steps per update. The learning rate decreases linearly from 0.0001 after episode 10,000 to 0.00001 at episode 30,000. The clip is 0.10. Compare checkpoints on validation before running the final test.

### Progressive curriculum

| Episodes | T1 pairs | T2 pairs | T3 pairs |
|---|---:|---:|---:|
| 1–100 | 1 | 1 | 1 |
| 101–300 | 4–9 | 1–2 | 2–4 |
| 301–600 | 9–15 | 2–3 | 4–6 |
| 601–30,000 | 15 | 3 | 6 |

The three inclusive endpoints are `one_demand_episodes`, `two_demand_episodes` and `curriculum_end`. The second key keeps its original name for compatibility. It controls when the low-contention phase ends. Stage limits are 25% and 60% of each topology's pair count, rounded up. Each episode draws a count uniformly in the inclusive range, then samples distinct pairs. To train one all-pairs policy, set all three endpoints to zero and disable the ablation.

### Reward units

Let ρ be StratoQ's served fraction in a slot, and let L and H be the weaker and stronger of the SCAR-Q and MCR-Q reference fractions for that same slot. SCAR-Q and MCR-Q use independent full-horizon offline solves. MCR-Q uses the slotwise mean of `training.mcr_reference_samples` schedules in training and `offline.mcr_samples` schedules in frozen validation. The denominator is the sum of requested rates plus `reward_epsilon` for each positive request. A slot with no requests contributes zero.

```text
delta = ρ − H
win = max(0, delta)
shaped_win = 1 − (1 − win)^alpha
raw_t = delta + reward_win_bonus × (shaped_win − win) − reward_loss_penalty × max(0, L − ρ)
PPO reward_t = episode_reward_scale × raw_t / N
episode total = episode_reward_scale × mean(raw_t)
```

A positive slot score beats both references. Matching the stronger reference yields zero, and falling below both incurs an extra penalty. A zero episode total can also arise from offsetting gains and losses. With the default bonus of 1, the slope at a small positive lead is alpha. A bonus of 0 makes wins linear. Intermediate values blend linear and shaped wins. The extra loss penalty is 0.5. With scale 100 the theoretical bounds are −150 and +100. To reproduce the previous offline-guided formula, use `alpha = 2.0` with the default bonus and penalty. The achievable upper bound depends on the reference performance. This score measures relative performance and is distinct from percent served.

The scale is applied before advantage estimation, equally for training and validation. All N slots have the same duration, so their weights sum to one even for a shortened run. A constant raw score of −0.1 yields −10 for 1440, 144 or 48 slots. Changing the grid still changes decisions, QKP dynamics, sampled trajectories, per-step discounting and optimizer step counts. The default `gamma` and `gae_lambda` remain per decision. The normalization only fixes the scale of the undiscounted episode total.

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

Building LOWTRAN requires a C compiler and GNU Fortran. The full archive includes the original Fortran source, the flight trace and all eight ERA5 files. Build the native extension locally on a fresh installation. An existing working installation only needs the update archive.

Check the extension from the project root before a long run.

```sh
python -c "from balloon_qnet.balloon_qnet.transmittance import slant; print(slant(0,25,1550,30))"
```

Run `python -m unittest discover -s tests -p "test_weather_training.py" -v` to check the exposure schedule, weather isolation and resume logic. The numerical SKR check runs both setup paths on identical one-slot T2 geometry with all five weather cases when LOWTRAN and its dependencies are available.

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

This uses the first reported failing scenario (24 slots at the current settings). Start with `relax=true`, then repeat with `relax=false` after restarting the kernel. The actual solved modes are logged and saved separately. If the latter times out, check the native Gurobi log for the MIP start, presolve, solution count, incumbent and bound. Increasing the time limit may help, but cannot guarantee convergence.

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

Resume requires matching numerical settings and hashes, including the full ordered grid. Derived interpolated estimates are regenerated after updates.

New results default to `results_weather_30k`. Each stage accepts these modes.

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

Keep previous results in their existing folders. The full source archive omits prior results and trained policies. The legacy migration utility predates the normalized training format and cannot convert policy checkpoints.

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
# Complete the current hourly relaxed evaluation using CPLEX.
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
