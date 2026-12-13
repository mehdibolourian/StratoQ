# StratoQ paper experiments

Code for *StratoQ: Planning and Dynamic Management of QKD Networks with Stratospheric Balloons*.

Run the notebooks from this directory. Use Python 3.12, a C compiler and GNU Fortran for the bundled LOWTRAN atmospheric model.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
(
  cd balloon_qnet/balloon_qnet/lowtran_piccia
  FFLAGS=-std=legacy python -m numpy.f2py -c --backend meson -m lowtran7 fortran/lowtran7.f
)
jupyter lab
```

## Notebooks

| Notebook | Figures and controls |
| --- | --- |
| `hap-qkd-skr-calc.ipynb` | 2–3, free-space and fiber SKR, and the 24-hour HAP trace. Set `mobility.flight_test_csv` to regenerate the separate ascent/descent plot in Fig. 5b. |
| `hap-qkd-planning.ipynb` | 4, HAP flight planning for 1–20 platforms. Install the optional `pyscipopt` package to run both placement optimizations. Set `planning.run_mip = false` to run the placement heuristics alone. |
| `hap-qkd-qkptimeslot.ipynb` | 7–9, daily demand profiles, slot granularity and QKP storage. |
| `stratoq_evaluation.ipynb` | 10–11, PPO training, curriculum ablation and the held-out 24-hour comparison with MIP, SCAR-Q and MCR-Q. Use `[simulations]` to select stages and `training = "read"` to use an existing checkpoint. |

## Configure the experiments

Edit `config.toml`, then restart the notebook kernel. It groups the defaults by network, mobility, optical channel and weather, demand, QKP, planning, evaluation and PPO. The notebook calls take explicit overrides, for example:

```python
outputs = run_channel_figures(
    modes={"zenith": "redo", "real_trajectory": "read"},
    zenith_options={"fog_visibility_km": (10.0, 2.0), "y_limits": (0, 165)},
)
show_saved_runs(outputs)
```

The default Figure 2b reproduces the archived fog band at 1 km and 0.2 km visibility. Table II's 10 km and 2 km are in `[channel.weather.light_fog]` and `[channel.weather.dense_fog]`. The notebook uses `[zenith].fog_visibility_km` for the published plot. Both use a 0.5 km fog layer. The daily SKR demand profile uses the paper's sine-to-the-fourth formula with configurable amplitude, noise and distance scaling.

Use `network.slots` for a short check. Set `training.episodes` and `training.frozen_interval` to control training and monitoring. For a short offline check, select one topology and clear-sky weather, reduce `evaluation_sweep.count`, and skip training and StratoQ. The full sweep and global optimization can take hours.

The evaluation notebook has independent cells for Figure 10a, training, MIP, SCAR-Q, MCR-Q, held-out StratoQ, and Figure 11. Run the trajectories cell once before training. Every HAP in a scenario follows the same date's saved trajectory, shifted to its own starting position. The date colors and 3D viewing angles are in `[mobility.training_trajectory_colors]` and `[mobility.training_trajectory_figure]`.

To run a single baseline, use its cell with `mode="redo"`. Use `mode="read"` to open its saved CSV and plots. The Figure 11 cell reads the latest complete results for the selected algorithms, even in a fresh kernel. For a baseline-only plot, pass `algorithms=("optimal", "scarq", "mcrq")` to that cell. Use the same network, weather, demand levels and horizon for runs you compare. The combined Optimal curve includes only certified points. The separate MIP plot also shows available uncertified incumbents. The CSV stores solver status, bound, gap and solver messages.

Set `training.run_ablation = false` to run only curriculum training. By default, Figure 10b (`learning.pdf`) plots the rolling mean of total episode reward for both runs using `training.reward_average_window`. Both start with the same seed, topology and trajectory order, demand samples and PPO settings. The ablation enables all demands from episode 1. Figure 11 uses the curriculum checkpoint.

## Run, read and back up results

Set `execution.mode` for the default, then use `[simulations]` to enable stages or give each stage its own mode. Notebook `mode` or `modes` arguments take precedence.

| Mode | Behavior |
| --- | --- |
| `redo` | Start the selected simulation from scratch. |
| `read` | Open its latest complete data and figures without recomputing. |
| `resume` | Use an interrupted run's training checkpoint and completed channel files where available. Other stages rerun their unfinished sweep. |
| `skip` | Omit the selected simulation. |

Each stage has a directory under `results/`. While it runs, check `in-progress/progress.jsonl` and the CSVs being written there. Completed references (`trajectories.npz`) and both `multi_date_hap_coordinates_*.pdf` files are in the `training_trajectories` stage. Training keeps a copy of the references with `episodes.csv`, `frozen.csv` and `checkpoint.pt` under `stratoq/training/` inside its run. The ablation uses the adjacent `training_no_curriculum/` directory. Each held-out algorithm saves its own `runs.csv` and PDFs in its run. The comparison records which saved runs it used.

`latest.json` points to the complete current run in `completed/` and the previous complete run in `backup/`. Publication changes both pointers together after the new run finishes. A failed rerun leaves both previous versions available. Each complete run includes its `config.toml` and the notebook overrides in `run.json`. Existing top-level result files from older releases can be kept alongside these snapshots.

Figure 8a preserves the original calculation. It samples every `T`-th flight record and divides the HAP's 3D displacement by its starting slant range. Record spacing varies. Figure 8b uses elapsed-time slots and measures the change in the ground station’s pointing direction from the start of each complete slot. It checks all recorded positions and interpolates the slot boundaries. “Maximum Drift” is the largest change across slots. “Mean Drift” is the mean of the largest changes in each slot. Both calculations are in `mobility.slot_granularity_drift()`. To regenerate only Figure 8, run `run_qkp_studies(modes={"slot_granularity": "redo", "demand_profiles": "skip", "qkp": "skip"})`.

Figure 11 algorithms can share a channel cache. Set `execution.reuse_evaluation_channels = false` to recalculate held-out channel capacities in a fresh evaluation run.

Figure 9 uses the archived full-day, fixed-path linear program to maximize served keys. The plotted storage value (`peak_stored_keys`) is the highest combined net addition in one slot. The CSV also records the highest accumulated inventory (`peak_pool_keys`). The objective can have multiple optimal delivery schedules, so peak values can differ across solvers even when they serve the same total. `[qkp]` defaults to the archived clear-sky geometry and multiplicative demand noise. The January 20 curve uses the bundled ERA5 weather. Set `qkp = "redo"` in `[simulations]` to refresh saved Figure 9 results.

## Inputs

- `dataset/balloon_sim_data.csv` is the bundled 24-hour trace. Set `mobility.flight_test_csv` when you have the separate ascent/descent trace for Figure 5b.
- [The eight ERA5 date subsets](dataset/era5/README.md) are bundled. To use local overrides, place date-specific `era5_wind_YYYY-MM-DD.nc` or `era5_weather_YYYY-MM-DD.nc` in `mobility.era5_override_dir`. Additional dates can be downloaded with a configured Copernicus Climate Data Store account and accepted ERA5 terms.
- The bundled channel code carries its original MIT license. The archive did not specify a license for the StratoQ source or redistribution terms for the flight data.
