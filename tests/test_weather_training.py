"""Weather, exposure, and checkpoint regression tests."""
from collections import Counter
from contextlib import redirect_stdout
import csv
import importlib.util
from io import StringIO
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from config import CONFIG
from jobs import scenario_digest
from problems.training_schedule import scenario_for_episode, scenario_order
import setup


class WeatherTraining(unittest.TestCase):
    def test_hourly_schedule(self):
        keys = list(product((1, 2, 3), range(5), setup.WEATHER_SCENARIOS))
        settings = dict(weight_start_episode=1, topology_weights={"1": 6, "2": 1, "3": 1})
        weighted = scenario_order(keys, settings)
        def draw(i):
            return scenario_for_episode(keys, weighted, 1, 42, i)
        schedule = [draw(i) for i in range(1, 30001)]
        self.assertEqual(schedule[12347:12375], [draw(i) for i in range(12348, 12376)])
        for i in range(0, len(schedule), 8):
            self.assertEqual(Counter(t for t, _, _ in schedule[i:i+8]), {1: 6, 2: 1, 3: 1})
        self.assertEqual(Counter(schedule), {k: 900 if k[0] == 1 else 150 for k in keys})
        self.assertEqual(Counter(w for _, _, w in schedule), dict.fromkeys(setup.WEATHER_SCENARIOS, 6000))

    def test_same_weather_path_and_separate_capacity_arrays(self):
        syst = setup.make_system(3600)
        trace = (np.linspace(279., 279.2, 24), np.full(24, 49.), np.full(24, 20.6))
        weather = setup.WEATHER_SCENARIOS
        calls = []
        def populate(links, syst, *, wind_speed, weather_model, result_file,
                     archived_clear_geometry, **kwargs):
            name = weather_model or ("Clear Sky Windy" if wind_speed == CONFIG["channel"]["windy"]["u_rms"]
                                     else "Clear Sky")
            calls.append((name, wind_speed, archived_clear_geometry, result_file))
            for edge in links:
                edge.K_MAX = [weather.index(name) + 1.] * len(syst.T)

        def same_track(source, haps, syst):
            setup.apply_trajectory(haps, *trace)

        with patch.object(setup, "QKDWeatherModel", side_effect=lambda date, *a, **kw: date), \
             patch.object(setup, "populate_key_rates", populate), \
             patch.object(setup, "update_coordinates", same_track):
            cases, _ = setup.init_setup_training_online(trajectories={"wind": trace}, syst=syst, progress=False)
            evaluation = setup.init_setup_real_online_weather(syst=syst, progress=False)
        self.assertEqual([c[0] for c in calls], list(weather) * 2)
        self.assertEqual(len(set(c[-1] for c in calls)), len(calls))
        self.assertFalse(any(c[2] for c in calls))
        for (t, w), scenario in evaluation.items():
            train = cases[t, "wind", w]
            self.assertEqual(scenario_digest(train), scenario_digest(scenario))
            self.assertEqual(train[2][0].K_MAX[0], weather.index(w) + 1.)

    @unittest.skipUnless(importlib.util.find_spec("xarray"), "xarray required")
    def test_native_skr_on_matching_geometry(self):
        from balloon_qnet.balloon_qnet.lowtran_piccia import ensure_lowtran
        try:
            ensure_lowtran()
        except ImportError:
            self.skipTest("Build LOWTRAN7 to compare numerical SKR")
        trace = ([279.], [49.], [20.6])
        with TemporaryDirectory() as folder, patch.object(
                setup, "update_coordinates", lambda method, haps, syst: setup.apply_trajectory(haps, *trace)):
            inputs = dict(topologies=(2,), syst=setup.make_system(3600, slots=1), results_dir=folder,
                          workers=1, progress=False)
            train, _ = setup.init_setup_training_online(trajectories={"wind": trace}, **inputs)
            evaluation = setup.init_setup_real_online_weather(**inputs)
            for (t, weather), scenario in evaluation.items():
                expected = [edge.K_MAX for edge in scenario[2]]
                actual = [edge.K_MAX for edge in train[t, "wind", weather][2]]
                np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch required")
    def test_resume_partway_through_multiple_validation_means(self):
        from problems import online
        from test_training_feedback import network
        def solve(scenario, t, choice, requested, stored, **kw):
            return np.minimum(requested, 3500.) * choice[0], stored
        def references(scenario, rates, active, requests, *args):
            return np.zeros_like(requests), np.zeros_like(requests), False

        train = {(1, "wind", w): network() for w in ("Clear Sky", "Clear Sky Windy")}
        frozen = {(1, w): network(altitude=25.) for w in ("Clear Sky", "Clear Sky Windy")}
        original = online._run_episode
        attempts = []
        def interrupt(*args, **kwargs):
            if kwargs.get("demands") is not None:
                attempts.append(kwargs["slot_file"])
                if len(attempts) == 3:
                    raise KeyboardInterrupt
            return original(*args, **kwargs)
        with TemporaryDirectory() as folder, redirect_stdout(StringIO()), \
             patch.object(online, "online_sekret", solve), patch.object(online, "offline_traces", references), \
             patch.dict(online._TRAINING, keep_best=2, frozen_before_training=True, save_slot_traces=True), \
             patch.dict(online._PPO, update_every_episodes=2):
            root = Path(folder)
            opts = dict(episodes=4, eval_interval=2, evaluation_mean=[3.01, 20.01], device="cpu",
                        evaluation_scenarios=frozen, output_dir=root)
            with patch.object(online, "_run_episode", interrupt), self.assertRaises(KeyboardInterrupt):
                online.train_stratoq(train, **opts)
            online.train_stratoq(train, **opts)
            online.train_stratoq(train, **opts)
            with (root / "frozen.csv").open() as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(Counter(row["episode"] for row in rows), dict.fromkeys(["0", "1", "2", "4"], 4))
            self.assertEqual(len({r["slot_file"] for r in rows}), 16)
            self.assertTrue(all((root / r["slot_file"]).is_file() for r in rows))
            with (root / "frozen_summary.csv").open() as file:
                ranked = sorted(csv.DictReader(file), key=lambda r: (-float(r["selection_pct"]), int(r["episode"])))
            expected = [int(r["episode"]) for r in ranked[:2]]
            self.assertEqual({int(p.stem[3:]) for p in (root / "top").glob("ep_*.pt")}, set(expected))
            self.assertEqual(online._read_checkpoint(root / "best.pt")["best_episode"], expected[0])
            online.load_stratoq(root, episode=expected[1], device="cpu")
