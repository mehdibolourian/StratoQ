"""Small deterministic checks for reward units, frozen cases and on-policy updates."""
import csv
import importlib.util
import tempfile
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np

from data import demand
from test_stratoq import tiny_network


def network(n=4, theta=600, altitude=21.0):
    gs, haps, links, _, syst, _, _ = tiny_network()
    syst.T = range(n)
    syst.THETA = theta
    haps[0].lg = [279.05] * n
    haps[0].la = [48.05] * n
    haps[0].H = [altitude] * n
    for edge in links:
        edge.K_MAX = [3500.] * n
    return gs, haps, links, syst, np.ones((2, n), bool)


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


@unittest.skipUnless(all(importlib.util.find_spec(m) for m in ("torch", "filelock", "tqdm")), "PPO unavailable")
class Feedback(unittest.TestCase):
    def setUp(self):
        from problems import online
        self.o = online
        self.train = {(1, "ERA5"): network()}
        self.frozen = {(1, "Clear Sky"): network(altitude=25.)}

    def test_normalized_rollout_and_total(self):
        o = self.o
        class FixedPolicy:
            def act(self, *args):
                return np.array([1]), 0., 0.
        def lp(scenario, t, choice, requested, stored, **kw):
            return requested * choice[0], stored
        with patch.object(o, 'online_sekret', lp), patch.dict(o._TRAINING, episode_reward_scale=100., reward_epsilon=0.):
            for theta in (60, 300, 600, 1800):
                n = 86400 // theta
                raw = network(n, theta)
                scenario = o._Scenario(raw, o._StateEncoder(raw))
                for action, expected in [(0, 100.), (1, 0.)]:
                    with patch.object(o, '_scarq', return_value=np.array([action])), patch.object(o, '_mcrq', return_value=np.array([action])):
                        rollout, metrics = o._run_episode(FixedPolicy(), scenario, 1., np.ones(1,bool),
                            np.random.default_rng(1), generator=True, references=True,
                            demands=[demand([1000.] * n, *raw[0])])
                        self.assertAlmostEqual(sum(r[-1] for r in rollout), expected)
                        self.assertAlmostEqual(metrics['reward'], expected)
                        self.assertAlmostEqual(metrics['mean_slot_reward'], expected / n)
                        self.assertAlmostEqual(metrics['raw_mean_slot_reward'], expected / 100)
                        self.assertEqual(metrics['served_pct'], 100.)
                        self.assertEqual(metrics['served_keys'], 86400000.)

    def test_reward_penalties(self):
        o = self.o
        with patch.dict(o._TRAINING, reward_epsilon=0.):
            def score(*parts):
                return o._reward(*(np.array([p], dtype=float) for p in parts))
            self.assertEqual(score(0, 0, 0, 0), 0.)
            self.assertEqual(score(1, 0, 1, 1), -2.)
            self.assertAlmostEqual(score(1, .3, .5, .7), -.6)
            self.assertAlmostEqual(score(1, .6, .5, .7), -.1)
            self.assertAlmostEqual(score(1, .9, .5, .7), .2)

    def test_default_frozen_grid(self):
        import setup
        from mobility import load_flight_trajectory
        from demands import evaluation_demands
        syst = setup.make_system(1800)
        with patch("setup._channel"):
            cases = setup.init_setup_real_online_weather(
                (1,2,3), ["Clear Sky"], syst=syst, progress=False)
        self.assertEqual(list(cases), [(1,"Clear Sky"), (2,"Clear Sky"), (3,"Clear Sky")])
        altitude = load_flight_trajectory(np.arange(48)*1800)[2]
        for gs, haps, _, _, _ in cases.values():
            np.testing.assert_array_equal(haps[0].H, altitude)
            self.assertEqual(len(evaluation_demands(gs, syst, 7.01, 42)), len(gs)*(len(gs)-1)//2)

    def test_no_trajectory_leakage(self):
        same = deepcopy(self.train[1, "ERA5"])
        same[2][0].K_MAX[0] = 1.0
        with self.assertRaisesRegex(ValueError, 'trajectory'):
            self.o._validate_split(self.train, {(1, 'windy'): same})

    def test_summary_weighting(self):
        def case(keys, total, score):
            return dict(episode=1, policy=1, served_keys=keys, requested_keys=total, reward=score)
        summary = self.o._validation_summary([case(1, 1, 1), case(0, 9, -3)], None)
        self.assertEqual(summary["served_pct"], 10)
        self.assertEqual(summary["mean_total_reward"], -1)
        next_row = self.o._validation_summary([case(2, 10, 0)], summary)
        self.assertEqual(next_row["delta_served_pp"], 10)
        self.assertEqual(next_row["delta_mean_total_reward"], 1)

    def test_training_resume_and_validation_isolation(self):
        import torch
        o = self.o
        def lp(scenario, t, choice, requested, stored, **kwargs):
            return np.minimum(requested, 3500.) * choice[0], stored
        with tempfile.TemporaryDirectory() as tmp, patch.object(o, "online_sekret", lp), \
                patch.dict(o._TRAINING, log_interval=1, reward_average_window=2, frozen_before_training=True), \
                patch.dict(o._PPO, update_every_episodes=2, epochs=2, batch_size=3):
            root = Path(tmp)
            options = dict(episodes=5, eval_interval=2, device="cpu", seed=42)
            def run(name, frozen=True):
                return o.train_stratoq(self.train, output_dir=root / name,
                    evaluation_scenarios=self.frozen if frozen else None, **options)
            log = StringIO()
            with redirect_stdout(log):
                agent = run("clean")
            self.assertEqual(log.getvalue().count("[StratoQ training | Curriculum] Episode "), 5)
            self.assertIn("PPO update #1 after ep 2", log.getvalue())
            self.assertIn("greedy, no learning", log.getvalue())
            rows = read(root / "clean/episodes.csv")
            self.assertEqual([int(r["optimizer_steps"]) for r in rows], [0, 6, 0, 6, 4])
            self.assertEqual([int(r["policy_before"]) for r in rows], [0, 0, 1, 1, 2])
            for i, row in enumerate(rows):
                avg = np.mean([float(r["reward"]) for r in rows[max(0,i-1):i+1]])
                self.assertAlmostEqual(float(row["rolling_mean_total_reward"]), avg)
            validations = read(root / "clean/frozen_summary.csv")
            self.assertEqual([int(r["episode"]) for r in validations], [0, 1, 2, 4, 5])
            self.assertEqual(validations[0]["served_pct"], validations[1]["served_pct"])
            original = o._run_episode
            def interrupt(*args, **kwargs):
                if kwargs.get("demands") is not None and (root / 'resume/episodes.csv').exists() and len(read(root / 'resume/episodes.csv')) == 1:
                    raise KeyboardInterrupt()
                return original(*args, **kwargs)
            with redirect_stdout(StringIO()):
                with patch.object(o, "_run_episode", interrupt), self.assertRaises(KeyboardInterrupt):
                    run("resume")
                restored = run("resume")
                no_frozen = run("train_only", False)
                run("resume")
            for name in ("episodes.csv", "frozen.csv", "frozen_summary.csv"):
                self.assertEqual((root/"clean"/name).read_bytes(), (root/"resume"/name).read_bytes())
            for key, tensor in agent.model.state_dict().items():
                for other in [restored, no_frozen]:
                    self.assertTrue(torch.equal(tensor, other.model.state_dict()[key]))

    def test_bad_intervals(self):
        for settings, key in ((self.o._PPO, "update_every_episodes"), (self.o._TRAINING, "reward_average_window"),
                              (self.o._TRAINING, "episode_reward_scale"), (self.o._TRAINING, "log_interval")):
            with patch.dict(settings, {key: 0}), self.assertRaisesRegex(ValueError, key):
                self.o.train_stratoq(self.train)


if __name__ == "__main__":
    unittest.main()
