"""Paired comparison, uniform baseline exposure and reward accounting."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import importlib.util
import unittest

import numpy as np
import pandas as pd

from plot import checkpoints, compare_policies, paired_service, plot_study


class PairedTests(unittest.TestCase):
    def test_low_and_high_demand_ranking(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "top").mkdir()
            (folder / "top" / "ep_000001.pt").touch()
            rows = [dict(episode=e, topology=1, weather="Clear Sky", mean_kbps=rate,
                         served_keys=served, requested_keys=rate)
                    for e, rate, served in [(1, 3, 3), (1, 21, 0), (2, 3, .9), (2, 21, 6.3)]]
            pd.DataFrame(rows).to_csv(folder / "frozen.csv", index=False)
            ranked = checkpoints(folder)
            self.assertEqual(ranked.episode.tolist(), [1, 2])
            self.assertEqual(ranked.retained.tolist(), [True, False])
            self.assertEqual(ranked.iloc[0].T1_clear_low_pct, 100)
            self.assertEqual(checkpoints(folder, "pooled").episode.tolist(), [2, 1])

    def test_measured_flight_pairing(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            a, b = root / "guided", root / "baseline"
            rows = pd.DataFrame([dict(topology=1, weather="Clear Sky", mean_kbps=i,
                                     requested_keys=100, served_keys=50, slot_seconds=3600, slots=24,
                                     status="ok", input_sha256=f"hash{i}", demand_count=15) for i in (1, 2)])
            rel = Path("stratoq/evaluation/runs.csv")
            for folder in (a, b):
                (folder / rel.parent).mkdir(parents=True)
            rows.to_csv(a / rel, index=False)
            rows.loc[0, "served_keys"] = 40
            rows.loc[1, "status"] = "skipped"
            rows.to_csv(b / rel, index=False)
            summary = compare_policies(a, b, output_dir=root)
            self.assertEqual(summary.loc[1, "paired"], 1)
            self.assertEqual(summary.loc[1, "gap_pp"], 10)
            rows.loc[0, "input_sha256"] = "mismatch"
            rows.to_csv(b / rel, index=False)
            with self.assertRaises(ValueError):
                compare_policies(a, b, output_dir=root)

    def test_ratio_and_mismatch(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            a, b = root / "a", root / "b"
            a.mkdir()
            b.mkdir()
            rows = [dict(episode=e, topology=1, weather="Clear Sky", mean_kbps=nominal,
                         input_sha256=str(nominal) + "hash", active_demands=15, slots=24,
                         slot_seconds=3600, trajectory="validation", seed=42,
                         requested_keys=nominal, served_keys=1 if nominal==1 else 0)
                    for e in (0, 1, 8) for nominal in (1, 9)]
            df = pd.DataFrame(rows)
            df.to_csv(a/"frozen.csv", index=False)
            pd.DataFrame(dict(episode=range(1,9), reward=range(8))).to_csv(a/"episodes.csv", index=False)
            df["served_keys"] = df.requested_keys * .25
            df.iloc[::-1].to_csv(b/"frozen.csv", index=False)
            score = plot_study(a, b, output_dir=root, show=False)
            self.assertTrue((score.stratoq_pct == 50).all())
            self.assertTrue((score.stratoq_pooled_pct == 10).all())
            self.assertTrue((score.gap_pp == 25).all())
            self.assertEqual(len(pd.read_csv(root / "validation_pairs.csv")), 6)
            for bad in (df.iloc[:-1], pd.concat([df,df]), df.assign(input_sha256="different")):
                bad.to_csv(b/"frozen.csv", index=False)
                with self.assertRaises(ValueError):
                    paired_service(a, b)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch required")
    def test_reward_is_total_fraction(self):
        from problems import online
        from test_training_feedback import network
        from data import demand
        raw = network(n=2,theta=3600)
        scenario = online._Scenario(raw, online._StateEncoder(raw))
        demands = [demand([1.,9.], *raw[0])]
        class Fixed:
            def act(self, *args):
                return np.array([1]), 0., 0.
        def solve(scenario, t, choice, requested, stored, **options):
            return requested * (t == 0), stored
        with patch.object(online, "online_sekret", solve), \
             patch.object(online, "offline_traces", side_effect=AssertionError("heuristics called")), \
             patch.dict(online._TRAINING, episode_reward_scale=100.):
            rollout, metrics = online._run_episode(Fixed(), scenario, 1., np.ones(1,bool),
                np.random.default_rng(1), generator=object(), demands=demands, ablation=True)
        self.assertEqual(metrics["served_pct"], 10.)
        self.assertEqual(sum(step[-1] for step in rollout), 10.)
        self.assertIsNone(metrics["scarq_reference_keys"])
        self.assertIsNone(metrics["mcrq_reference_keys"])
