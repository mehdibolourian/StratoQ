# StratoQ

Use Python 3.12 with a licensed Gurobi installation, a C compiler and GNU Fortran. Install CPLEX and DOcplex only for the optional CPLEX backend.

```sh
python -m pip install -r requirements.txt
cd balloon_qnet/balloon_qnet/lowtran_piccia
FFLAGS=-std=legacy python -m numpy.f2py -c --backend meson -m lowtran7 fortran/lowtran7.f
cd ../../..
python -m jupyterlab
```

Edit `config.toml` before starting the kernel. Run sections 1–3 of `stratoq_evaluation.ipynb`. Validation ranks saved policies by the mean served fraction across cases. All runs use `results/` and resume by default.

For completed hourly runs, point `execution.results_dir` to the existing folder and set `simulations.training = "read"`. Use `"read"` for completed reference grids too. Keep the original code for unfinished older runs.

Enable `training.run_ablation` for section 4 after finalizing the policy. Set `training.evaluate_ablation` for a measured-flight comparison as well. Figure cells read saved CSVs. Adjust `style` and rerun those cells to resize the PDFs.
