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
            for theta in (60, 300, 600, 1800, 3600):
                n = 86400 // theta
                raw = network(n, theta)
                scenario = o._Scenario(raw, o._StateEncoder(raw))
                for action, expected in [(0, 100.), (1, 0.)]:
                    trace = np.full((n, 1), 1000. * action)
                    with patch.object(o, 'offline_traces', return_value=(trace, trace, False)):
                        rollout, metrics = o._run_episode(FixedPolicy(), scenario, 1., np.ones(1,bool),
                            np.random.default_rng(1), generator=True, references=True,
                            demands=[demand([1000.] * n, *raw[0])])
                        self.assertAlmostEqual(sum(r[-1] for r in rollout), expected)
                        self.assertAlmostEqual(metrics['reward'], expected)
                        self.assertAlmostEqual(metrics['mean_slot_reward'], expected / n)
                        self.assertAlmostEqual(metrics['raw_mean_slot_reward'], expected / 100)
                        self.assertEqual(metrics['served_pct'], 100.)
                        self.assertEqual(metrics['win_slots'], n if action == 0 else 0)
                        self.assertEqual(metrics['tie_slots'], n if action == 1 else 0)
                        self.assertEqual(metrics['loss_slots'], 0)
                        self.assertEqual(metrics['served_keys'], 86400000.)

    def test_reward_penalties(self):
        o = self.o
        with patch.dict(o._TRAINING, reward_epsilon=0., alpha=2., reward_win_bonus=1., reward_loss_penalty=.5):
            def score(*parts):
                return o._reward(*(np.array([p], dtype=float) for p in parts))
            self.assertEqual(score(0, 0, 0, 0), 0.)
            self.assertEqual(score(1, 0, 1, 1), -1.5)
            self.assertAlmostEqual(score(1, .3, .5, .7), -.5)
            self.assertAlmostEqual(score(1, .6, .5, .7), -.1)
            self.assertAlmostEqual(score(1, .9, .5, .7), .36)
            self.assertAlmostEqual(score(1, .61, .4, .6), .0199)
            self.assertAlmostEqual(score(1, .6, .4, .6), 0.)
            self.assertAlmostEqual(score(1, 1., 0., 0.), 1.)
            for low,high in [(0.,0.), (0.1,0.75), (0.9,1.)]:
                values = np.array([score(1,x,low,high) for x in np.linspace(0.,1.,501)])
                self.assertTrue(np.all(np.diff(values) >= 0))
                self.assertTrue(np.all((-1.5 <= values) & (values <= 1.)))
            with patch.dict(o._TRAINING, reward_win_bonus=0., reward_loss_penalty=1.):
                self.assertAlmostEqual(score(1, .9, .5, .7), .2)
                self.assertAlmostEqual(score(1, .3, .5, .7), -.6)

    def test_configurable_win_exponent(self):
        o = self.o
        def score(served, low=0., high=0.):
            return o._reward(*(np.array([x]) for x in (1., served, low, high)))
        for alpha in (1, 2., 2.5, 3., 5.):
            with self.subTest(alpha=alpha), patch.dict(o._TRAINING, alpha=alpha,
                    reward_epsilon=0., reward_win_bonus=1., reward_loss_penalty=.5):
                o._validate_schedule()
                self.assertAlmostEqual(score(.61,.4,.6), 1-(1-.01)**alpha)
                self.assertEqual(score(.6,.4,.6), 0.)
                self.assertAlmostEqual(score(.3,.5,.7), -.5)
                self.assertAlmostEqual(score(.6,.5,.7), -.1)
                self.assertEqual(score(1.), 1.)
                self.assertAlmostEqual(score(1e-15)/1e-15, alpha)
                series = [score(x) for x in np.linspace(0., 1., 501)]
                self.assertTrue(np.all(np.diff(series) >= 0))
                self.assertTrue(all(0 <= x <= 1 for x in series))
                with patch.dict(o._TRAINING, reward_win_bonus=.5):
                    self.assertAlmostEqual(score(.2), .1 + .5*(1-.8**alpha))
                with patch.dict(o._TRAINING, reward_win_bonus=0.):
                    self.assertAlmostEqual(score(.2), .2)

    def test_invalid_alpha(self):
        for alpha in (True, "2.5", .9, -2, float("inf"), float("nan")):
            with self.subTest(alpha=alpha), patch.dict(self.o._TRAINING, alpha=alpha):
                with self.assertRaisesRegex(ValueError, "training.alpha"):
                    self.o._validate_schedule()

    def test_progressive_schedule_and_paired_rng(self):
        o = self.o
        with patch.dict(o._TRAINING, one_demand_episodes=100, two_demand_episodes=300,
                        curriculum_end=600, curriculum_low_fraction=.25, curriculum_mid_fraction=.6):
            for n, low, mid in [(15,4,9), (3,1,2), (6,2,4)]:
                for ep,lower,upper,stage in [(1,1,1,"one pair"), (100,1,1,"one pair"),
                        (101,low,mid,"low contention"), (300,low,mid,"low contention"),
                        (301,mid,n,"medium contention"), (600,mid,n,"medium contention"),
                        (601,n,n,"all pairs")]:
                    for seed in range(20):
                        a,b = np.random.default_rng(seed), np.random.default_rng(seed)
                        mask, phase = o._active_pairs(n,ep,a,True)
                        other, other_phase = o._active_pairs(n,ep,b,False)
                        self.assertTrue(lower <= mask.sum() <= upper)
                        self.assertEqual(phase,stage)
                        self.assertEqual(other_phase,"all pairs")
                        self.assertTrue(other.all())
                        self.assertEqual(a.random(),b.random())

    def test_schedule_guards(self):
        o = self.o
        for settings, key, val in [(o._TRAINING,"reward_win_bonus",1.01),
                (o._TRAINING,"reward_loss_penalty",-1), (o._TRAINING,"curriculum_end",-1),
                (o._TRAINING,"curriculum_mid_fraction",0.), (o._PPO,"max_grad_norm",0.)]:
            with patch.dict(settings,{key: val}), self.assertRaisesRegex(ValueError,key):
                o._validate_schedule()

    def test_hourly_update_and_clipping(self):
        import torch
        o = self.o
        def lp(scenario, t, choice, requested, stored, **kwargs):
            return np.minimum(requested,3500.) * choice[0], stored
        with tempfile.TemporaryDirectory() as tmp, patch.object(o,"online_sekret",lp), \
                patch.dict(o._PPO,update_every_episodes=4,epochs=4,batch_size=32,max_grad_norm=.5), \
                patch("torch.nn.utils.clip_grad_norm_",wraps=torch.nn.utils.clip_grad_norm_) as clip, \
                redirect_stdout(StringIO()):
            o.train_stratoq({(1,"hourly"):network(24,3600)},episodes=4,device="cpu",output_dir=tmp)
            rows=read(Path(tmp)/"episodes.csv")
            self.assertEqual([int(row["optimizer_steps"]) for row in rows],[0,0,0,12])
            self.assertEqual(clip.call_count,12)
            self.assertTrue(all(c.args[1]==.5 for c in clip.call_args_list))
            self.assertEqual(rows[0]["policy_entropy"],"")
            self.assertTrue(0 <= float(rows[-1]["policy_entropy"]) <= np.log(2)+1e-6)
            self.assertEqual(rows[-1]["update_first_episode"],"1")
            self.assertEqual(rows[-1]["update_last_episode"],"4")
            for r in rows:
                self.assertEqual(sum(int(r[k]) for k in ("win_slots","tie_slots","loss_slots")),24)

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
            return dict(episode=1, policy=1, served_keys=keys, requested_keys=total, reward=score, scarq_reference_keys=0., mcrq_reference_keys=0.)
        summary = self.o._validation_summary([case(1, 1, 1), case(0, 9, -3)], None)
        self.assertEqual(summary["served_pct"], 10)
        self.assertEqual(summary["mean_pct"], 50)
        with patch.dict(self.o._TRAINING, selection="mean"):
            self.assertEqual(self.o._validation_summary([case(1, 1, 1), case(0, 9, -3)], None)["selection_pct"], 50)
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
            lines = [line for line in log.getvalue().splitlines() if " | avg " in line]
            self.assertEqual(len(lines), 5)
            self.assertTrue(all(len(line) < 135 for line in lines))
            self.assertIn("Validation 2 |", log.getvalue())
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
