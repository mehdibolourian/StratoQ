# Hourly weather training update

The starting point is the tuned StratoQ code with the 30,000-episode hourly H128 settings. The update archive replaces the files below in the project root. Back up custom edits to those files first.

| File | Changes |
|---|---|
| `config.toml` | Fresh results root, 30,000 episodes, 3,600 s slots, topology weights 6/1/1 from episode 1. Demand coverage through 23.51 kb/s. Broader validation and five retained snapshots. |
| `setup.py` | Cross each training wind trajectory with the five configured evaluation weather conditions. Allocate separate links before each call to the existing channel code. |
| `problems/training_schedule.py` | Deterministic shuffled 6/1/1 exposure per eight episodes with exact balance across wind dates and weather per cycle. |
| `experiments.py` | Generate a separate simulated validation track. Use the measured flight only for the final evaluation. Add retained-episode selection and optional read-only baseline root. |
| `problems/online.py` | Log trajectory and weather separately. Resume partial validation by episode, topology, weather and demand. Keep top checkpoints by pooled service. |
| `jobs.py` | Include demand in frozen slot filenames so different demand levels cannot overwrite each other. |
| `stratoq_evaluation.ipynb` | Training, exposure tables, checkpoint ranking, high-demand T1 diagnostics and optional final evaluation. |
| `tests/test_weather_training.py` | Regression checks for counts, channel inputs, per-weather link isolation and interrupted multilevel validation. |
| `README.md`, `CHANGES.md` | Setup, resume, split, outputs and changes. |

The propagation model, LOWTRAN source, angular drift, weather thresholds, SKR calculation, demand formula, optimization formulations, reward, network architecture and PPO update equations remain unchanged. Training and checkpoint selection both use the same weather cases as final evaluation. Performance under unseen weather requires a separate experiment.
