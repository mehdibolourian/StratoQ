# Changes and verification

## Progressive training

- Hourly slots, 6,000 episodes per policy, paired curriculum and all-pairs runs. Results are isolated under `results_progressive`.
- Bounded positive reward bonus and smaller extra penalty below both references. Normalization still uses the actual slot count.
- Curriculum endpoints at episodes 100, 300 and 600, with demand counts scaled by topology.
- PPO updates every four episodes with four epochs, minibatches of 32, gradient norm clipping, slower entropy decay and a hidden width of 64.
- Added W/T/L counts and measured joint entropy. Earlier checkpoints support inference. Start new training with the revised settings.
- The unit tests cover the reward bounds, slot normalization, paired sampling, update cadence, clipping, validation and resume. The reduced notebook workflow uses substitute channel capacities on Linux because the bundled LOWTRAN extension targets macOS. No full training results are included for these settings.

## Previous release — Training feedback and slot-normalized rewards

- Every episode records pre-update performance, the PPO update episode, optimizer steps, total and mean slot reward, and a configurable trailing mean of totals.
- The PPO rollout and frozen scores use the same normalized reward. Configuration and score definitions are in README.md.
- Validation now reports each fixed case, changes from the previous checkpoint and the best pooled served percentage. An initial policy evaluation and a separate validation plot are enabled.
- Version 3 stores pending batches for resume. Version 2 policies remain available for inference. Fresh results use `results_normalized`.
- Verified 42 tests, including reward scaling, frozen-case isolation and interruption recovery. A reduced PPO/Gurobi run used substitute training capacities and a separate T2 check used saved clear-sky rates. The macOS LOWTRAN extension could not run in the Linux test environment. Full 4000-episode training was not attempted.

## Earlier release history

### Shared evaluation recovery

SCAR-Q, MCR-Q, StratoQ and both SEKRET reference modes now share the same
solver/range/overwrite/recovery pipeline in `reference_jobs.py`. Gurobi and
interpolation remain the defaults. MCR-Q preserves atomic sample groups, and
StratoQ handles explicit online solver failures with a full-case evaluation
budget. A larger-slot retry uses a freshly generated scenario of the same
horizon and the existing frozen policy. No optimization constraints, objectives,
heuristics, PPO training, channel model, or demand generation changed.
Recovery reports and separate plot markers apply to every algorithm. Bundled
numerical results and receipts are retained; `migrate_results.py` verifies prior
release fingerprints before updating compatible local metadata.

Verification: 35 tests discovered, 30 passed and 5 licensed-solver tests skipped.
Recovery tests use deterministic mock solver outcomes; actual full-day solves
and frozen-policy evaluation require the licensed solvers and PyTorch. All 53
prior result files other than run.json metadata were checked byte-for-byte.


## Current revision: restore the Archive solver

The provided log showed the integer reference running with ten jobs, one Gurobi thread per job, and a 120-second limit. Each of the first 30 cases stopped without a usable incumbent. A timeout without a solution is not a proof of infeasibility. Only the integer reference is shown in the supplied log; the supplied config disabled the separate relaxed stage.

| Before | Now |
|---|---|
| 1 MILP thread and 10 simultaneous jobs | 8 threads per MILP (Archive), 1 simultaneous offline case by default; general channel workers remain 10. |
| Offline cumulative inventory implemented with additional recursive QKP variables | The original prefix-sum QKP equations using a[e,t]. |
| Separate MILP, fixed-LP, and relaxed wrappers | One direct `offline()` function, selected by `relax` and optional fixed Z; no `sekret.py`, new type, sparse matrix or alternative optimizer. |
| MILP and relaxed case selection scattered across simulation flags | `[offline] relax` selects the formulation for the single notebook reference cell; both actual modes are named and stored separately. |
| LP inherited a restrictive global solver setup | Archive relaxed LP uses barrier, aggressive presolve, automatic solver threads and no default time limit. |
| No incumbent guidance | Optional fresh-key SCAR-Q start for MILP; only a search hint, not a change in formulation or an alternative reported result. Disable it for a cold start. |
| Failed cases could be saved and counted as completed | Missing-incumbent cases stop, emit native status/solution count/model size/runtime, and save failure diagnostics separately. Resume retries the failed case. |

The exact timing regression cannot be isolated without running the real solver on identical inputs with native logs. These changes restore the original search settings and cumulative formulation first, rather than trying arbitrary new solver parameters.

The original MILP time limit (120 s), MIP gap (1%), MIPFocus (0), Heuristics (0.1), Cuts (-1) and ImproveStartTime (60 s) are retained. The stored masks use variable bounds rather than separate zero-equality constraints, which impose the same restrictions. In this revision, no changes were made to the online formulation, PPO, channel physics, angular drift, demand generation or scheduling algorithms.

## Earlier corrections retained

- All algorithms receive the same actual demand arrays and use the same time grid and channels; MCR-Q randomizes schedules, not offered demand.
- The polished snapshot had continuous activation variables in its purported MILP; integer mode now uses binary z. Archive's relaxed reference uses continuous z and omits MTZ and demand/link coordination.
- Archive's single notebook plotting cell used the label “Optimal” for relaxed results and blended baseline values with the relaxed value for one StratoQ plot. This project plots only saved actual outcomes, and does not infer that this particular Archive cell generated the final paper figure.
- The corrected angular drift from the polished source stays unchanged. Setup remains scenario construction; parallel/job code stays outside the problem formulations.
- Full-index active-demand masking, active-path filtering, frozen greedy evaluation and training/evaluation separation remain in place. They still need real training and testing verification.

## Formulation details

- SEKRET uses Archive's source-to-destination MTZ ordering; the supplied paper's displayed Eq. (6) appears reversed relative to its prose and Archive.
- Archive uses r_1 <= K_REQ*z with a separate aggregate link-capacity bound. The bound is equivalent for binary activation given the demand-rate limit, but affects the LP relaxation; this convention is retained.
- QKP supplies only keys carried from earlier slots; no new QKP cap, activation penalty, path-pruning or objective is added. Inactive links block both fresh and stored flow as in Archive.
- Fixed activation schedules are validated against TX/RX limits and active masks before solving. The optional case-1 objective retains Archive's 1% multiobjective tolerance; the Figure 11 case-2 objective is total served bits.
- Returned MIP incumbents may differ if the time limit stops the search, even with equivalent formulations. The optional MIP start also changes the search trajectory, not the feasible region.

## Checks performed

- Python and notebook code syntax checked.
- Synthetic algebraic check of 60 MIP starts (30 scenarios with and without QKP): each start satisfies the generated variable bounds and constraints. Checks of 30 relaxed models confirmed continuous activation and omitted MTZ/coordination. This is not a Gurobi numerical solve.
- Ran the dependency-free tests and persistence/job tests, with test-only substitutes for unavailable FileLock/tqdm. Real lock contention and multiprocessing were not exercised; these substitutes are not included in the project.
- The included licensed tests are skipped when gurobipy or PyTorch is unavailable. No real Gurobi optimization or full-day policy training was performed here. Verify the single reported failing scenario before launching the full grid.

This deliverable includes the source and datasets, not old outputs, compiled binaries or previous checkpoints. The originals remain unmodified. The default 1800-second slot matches the user's debug config; 300 seconds matches the paper.

## Reference recovery update

- Added `reference_jobs.py` for the reference-only attempt journal, recovery and reporting.
- Added `offline.failure_mode` and `offline.retry_slot_minutes`; default is bracketed linear interpolation of missing served-key objectives.
- Coarser retries rebuild the scenario without changing the horizon. Raw base-grid results remain separate; figures identify estimated and mixed-slot points.
- Added full case/attempt tables and a final report, and preserved the supplied 589-case checkpoint.
- No changes to the Gurobi formulations, channel/mobility models, demand generation, SCAR-Q/MCR-Q or PPO implementation.

## Dual optimizer and case-range update

- Added CPLEX formulations in three separate modules, using IBM DOcplex and the CPLEX Python API; Gurobi remains the default.
- Added `solver`, inclusive `case_range`, and `overwrite` arguments to evaluation, plus optional named-result and channel-cache selection.
- Parent-side case merges retain all other cases, all MCR-Q samples, original input receipts and immutable previously published snapshots.
- Added solver/case-index provenance, superseded reference attempts, partial range reports and overwrite restart checkpoints.
- Included verified migration of the four supplied result snapshots; their original numerical data remain unchanged.
- Added coefficient-level offline formulation parity tests, range/restart tests, and optional actual CPLEX tiny-model tests.
