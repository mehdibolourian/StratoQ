# StratoQ

Use Python 3.12 with a licensed Gurobi installation, a C compiler and GNU Fortran. Install CPLEX and DOcplex only for the optional CPLEX backend.

```sh
python -m pip install -r requirements.txt
cd balloon_qnet/balloon_qnet/lowtran_piccia
FFLAGS=-std=legacy python -m numpy.f2py -c --backend meson -m lowtran7 fortran/lowtran7.f
cd ../../..
python -m jupyterlab
```

## Training

The 10-minute experiment uses 144 slots per day and saves runs in `results/10min/`. In `stratoq_evaluation.ipynb`, run through Section 2 for training and validation. Section 3 evaluates the selected policy on the measured flight.

To extend a run, increase only `episodes` under `[training]` in `config.toml` (for example, from 10000 to 12000). Keep `mode = "resume"`, the same results directory and stage, and `continue_from = ""`. Restart the kernel and rerun through Section 2. The limit is the total episode count. The latest training state resumes with its optimizer and pending rollouts. Validation selects a checkpoint for inference only.

The learning-rate schedule uses absolute episode numbers. If a previous limit forced a partial PPO update or an extra validation, extension restores the state before that step. Previous completed runs remain available. Use the same software, hardware and solver settings for reproducibility.

## Ablation

The ablation study is enabled by default. Run Section 4 after StratoQ completes 30,000 episodes. StratoQ and the baseline use the same validation instances. To extend both, run StratoQ first. Figure cells read saved results. Adjust `style` or `comparison_style` to resize the PDFs.

For completed hourly runs, restore the previous results directory and stage, set `saved_only = True` in the notebook and use the original hourly configuration.
