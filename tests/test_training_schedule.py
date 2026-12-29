"""Training schedules, episode limits and deterministic PPO continuation."""

from collections import Counter
from copy import deepcopy
import unittest

import numpy as np

from problems.training_schedule import check_parent, learning_rate, scenario_for_episode, scenario_order


class ScheduleTests(unittest.TestCase):
    keys = [(t, d) for t in (1, 2, 3) for d in range(5)]
    settings = {"weight_start_episode": 10001, "topology_weights": {"1": 3, "2": 1, "3": 1}}
    ppo = dict(learning_rate=1e-4, final_learning_rate=3e-5, lr_decay_start=10000, lr_decay_end=20000,
               update_every_episodes=4, hidden_size=64)

    def test_balanced_dates_and_resume(self):
        weighted = scenario_order(self.keys, self.settings)
        def case(ep):
            return scenario_for_episode(self.keys, weighted, 10001, 42, ep)
        self.assertEqual(len(weighted), 25)
        counts = Counter(case(ep) for ep in range(10001, 20001))
        for key in self.keys:
            self.assertEqual(counts[key], 1200 if key[0] == 1 else 400)
        # A restart partway through a cycle needs no mutable sampler state.
        cycle = [case(ep) for ep in range(10001, 10026)]
        self.assertEqual(Counter(cycle), Counter(weighted))
        self.assertEqual(cycle[11:], [case(ep) for ep in range(10012, 10026)])

    def test_uniform_control_and_initial_sequence(self):
        weighted = scenario_order(self.keys, self.settings)
        uniform = scenario_order(self.keys, dict(self.settings, topology_weights=dict.fromkeys("123", 1)))
        for ep in (1, 600, 10000, 10001, 18783, 20000):
            cycle, offset = divmod(ep - 1, len(self.keys))
            original = self.keys[np.random.default_rng([42, cycle]).permutation(len(self.keys))[offset]]
            self.assertEqual(scenario_for_episode(self.keys, uniform, 10001, 42, ep), original)
            if ep <= 10000:
                self.assertEqual(scenario_for_episode(self.keys, weighted, 10001, 42, ep), original)

    def test_linear_rate_and_invalid_settings(self):
        for ep, expected in [(1, 1e-4), (10000, 1e-4), (10004, 9.9972e-5), (15000, 6.5e-5),
                             (20000, 3e-5), (25000, 3e-5)]:
            self.assertAlmostEqual(learning_rate(ep, self.ppo), expected, places=14)
        for weight in (0, -1, 1.5, True):
            with self.assertRaises(ValueError):
                scenario_order(self.keys, dict(self.settings, topology_weights=dict.fromkeys("123", weight)))
        for change in (dict(lr_decay_start=20000), dict(final_learning_rate=0)):
            with self.assertRaises(ValueError):
                learning_rate(10001, dict(self.ppo, **change))

    def test_parent_must_match(self):
        old = dict(training=dict(episodes=10000, alpha=2.5),
                   ppo=dict(hidden_size=64, update_every_episodes=4, learning_rate=1e-4),
                   episodes=10000, seed=42, training_scenarios=["original"])
        parent = {"inputs": old, "schema": 3}
        new = dict(old, episodes=20000, training=dict(old["training"], episodes=20000, **self.settings),
                   ppo=self.ppo)
        self.assertEqual(check_parent(parent, new, 3), 10000)
        for change in (dict(episodes=10000), dict(seed=7), dict(training_scenarios=["other"]),
                       dict(ppo=dict(self.ppo, hidden_size=128)), dict(training=dict(new["training"], alpha=3))):
            with self.assertRaises(ValueError):
                check_parent(parent, dict(new, **change), 3)
        incomplete = deepcopy(parent)
        incomplete["inputs"]["episodes"] = 9999
        with self.assertRaises(ValueError):
            check_parent(incomplete, new, 3)


class ContinuationTests(unittest.TestCase):
    def test_split_and_uninterrupted_ppo_match(self):
        import importlib.util
        if any(importlib.util.find_spec(name) is None for name in ("torch", "filelock", "tqdm")):
            self.skipTest("PyTorch and progress dependencies required")
        from contextlib import redirect_stdout
        from io import StringIO
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        import torch
        from problems import online
        from test_training_feedback import network

        def solve(scenario, t, choice, requested, stored, **kwargs):
            return np.minimum(requested, 3500.) * choice[0], stored

        def traces(scenario, demands, active, requests, *args):
            return np.zeros_like(requests), np.zeros_like(requests), False

        scenarios = {(t, "test"): network() for t in (1, 2, 3)}
        with TemporaryDirectory() as folder, redirect_stdout(StringIO()), \
                patch.object(online, "online_sekret", solve), patch.object(online, "offline_traces", traces), \
                patch.dict(online._TRAINING, **ScheduleTests.settings, save_slot_traces=False), \
                patch.dict(online._PPO, update_every_episodes=4, lr_decay_start=4, lr_decay_end=8,
                           learning_rate=1e-4, final_learning_rate=3e-5):
            online._TRAINING["weight_start_episode"] = 5
            root = Path(folder)
            args = dict(training_scenarios=scenarios, device="cpu")
            online.train_stratoq(**args, episodes=4, output_dir=root/"parent")
            saved = (root/"parent/checkpoint.pt").read_bytes()
            child = online.train_stratoq(**args, episodes=8, output_dir=root/"child", parent_dir=root/"parent")
            whole = online.train_stratoq(**args, episodes=8, output_dir=root/"whole")
            self.assertEqual(saved, (root/"parent/checkpoint.pt").read_bytes())
            self.assertEqual(child.optimizer.param_groups[0]["lr"], 3e-5)
            self.assertEqual((root/"child/episodes.csv").read_bytes(), (root/"whole/episodes.csv").read_bytes())
            for key, value in child.model.state_dict().items():
                self.assertTrue(torch.equal(value, whole.model.state_dict()[key]))

            args.update(evaluation_scenarios={(1, "Clear Sky"): network(altitude=23.0)},
                        evaluation_mean=[0.01, 7.01], eval_interval=3)
            for count in (3, 4, 6, 8):
                with patch.dict(online._TRAINING, episodes=count):
                    resumed = online.train_stratoq(**args, episodes=count, output_dir=root/"resumed")
            with patch.dict(online._TRAINING, episodes=8):
                direct = online.train_stratoq(**args, episodes=8, output_dir=root/"direct")
            for name in ("episodes.csv", "frozen.csv", "frozen_summary.csv"):
                self.assertEqual((root/"resumed"/name).read_bytes(), (root/"direct"/name).read_bytes())
            for key, value in resumed.model.state_dict().items():
                self.assertTrue(torch.equal(value, direct.model.state_dict()[key]))
            for key, state in resumed.optimizer.state_dict()["state"].items():
                for name, tensor in state.items():
                    self.assertTrue(torch.equal(tensor, direct.optimizer.state_dict()["state"][key][name]))

    def test_raise_episode_limit(self):
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from config import CONFIG
        from runs import simulation_run, saved_run

        with TemporaryDirectory() as root, patch.dict(CONFIG["training"], episodes=10000):
            def run(seed=42):
                return simulation_run(root, "training", overrides={"seed": seed},
                                      training_episodes=CONFIG["training"]["episodes"])

            with run() as (folder, writable):
                self.assertTrue(writable)
                (folder / "state").write_text("10000")
            original = saved_run(root, "training")
            with run() as (folder, writable):
                self.assertFalse(writable)
                self.assertEqual(folder, original)
            CONFIG["training"]["episodes"] = 11000
            with self.assertRaises(KeyboardInterrupt), run() as (folder, writable):
                self.assertTrue(writable)
                self.assertEqual((folder / "state").read_text(), "10000")
                (folder / "state").write_text("10500")
                raise KeyboardInterrupt
            CONFIG["training"]["episodes"] = 12000
            with run() as (folder, writable):
                self.assertTrue(writable)
                self.assertEqual((folder / "state").read_text(), "10500")
                (folder / "state").write_text("12000")
            self.assertEqual((original / "state").read_text(), "10000")
            self.assertEqual((saved_run(root, "training") / "state").read_text(), "12000")
            with self.assertRaises(ValueError), run(seed=43):
                self.fail("Changed seed accepted")
            CONFIG["training"]["episodes"] = 10000
            with self.assertRaises(ValueError), run():
                self.fail("Lower episode limit accepted")
