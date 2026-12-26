"""Run from project root: python -m unittest discover -s tests -v."""
import ast
import importlib.util
import json
from pathlib import Path
from random import Random
import tempfile
import unittest

import numpy as np
from config import CONFIG
from data import gs, hap, link, demand, system
from demands import evaluation_demands
from problems.offline import scarq_schedule, mcrq_schedule, offline


def tiny_network():
    """One directed two-hop path; two slots, 10 s each, capacity 10 then 0 b/s."""
    syst = system(range(2), 10)
    gss = [gs(279.0, 48.0, 1, 1, 1e9, "A"), gs(279.1, 48.1, 1, 1, 1e9, "B")]
    haps = [hap([279.05]*2, [48.05]*2, [25.0]*2, 1, 1, 1e9, "H")]
    links = [link(gss[0], haps[0], [1]*2, [(0,0,0)]*2, [10., 0.]),
             link(haps[0], gss[1], [1]*2, [(0,0,0)]*2, [10., 0.])]
    demands = [demand([2., 8.], *gss)]
    return gss, haps, links, demands, syst, np.ones((1,2), bool), np.ones((2,2), bool)


class InputsAndSchedules(unittest.TestCase):
    def test_shared_demands(self):
        gss, _, _, _, syst, _, _ = tiny_network()
        a = evaluation_demands(gss, syst, 0.01, 42)
        b = evaluation_demands(gss, syst, 0.01, 42)
        np.testing.assert_array_equal([d.K_REQ for d in a], [d.K_REQ for d in b])
        self.assertEqual([(d.n1.tag,d.n2.tag) for d in a], [("A","B")])

    def test_scarq_uses_prior_qkp_without_activation(self):
        _, haps, links, demands, syst, da, la = tiny_network()
        z = scarq_schedule(haps, links, demands, syst, da, la)
        np.testing.assert_array_equal(z[:,0,:], [[1,0],[1,0]])

    def test_mcrq_respects_positive_capacity_and_mask(self):
        _, haps, links, demands, syst, da, la = tiny_network()
        z = mcrq_schedule(haps, links, demands, syst, da, la, rng=Random(42))
        np.testing.assert_array_equal(z[:,0,:], [[1,0],[1,0]])
        la[0,0] = False
        self.assertFalse(mcrq_schedule(haps, links, demands, syst, da, la, rng=Random(42)).any())

    def test_inactive_demand(self):
        _, haps, links, demands, syst, da, la = tiny_network()
        da[:] = False
        self.assertFalse(scarq_schedule(haps, links, demands, syst, da, la).any())
        self.assertFalse(mcrq_schedule(haps, links, demands, syst, da, la, rng=Random(42)).any())

    def test_invalid_fixed_z_detected_before_solver(self):
        gss, haps, links, demands, syst, da, la = tiny_network()
        la[0,0] = False
        with self.assertRaisesRegex(ValueError, "inactive"):
            offline(gss, haps, links, demands, True, 2, da, la, syst=syst, Z=np.ones((2,1,2)))

    def test_slot_and_resume(self):
        self.assertEqual(CONFIG["network"]["horizon_seconds"] % CONFIG["network"]["slot_seconds"], 0)
        self.assertTrue(isinstance(CONFIG["offline"]["relax"], bool))
        self.assertEqual(CONFIG["execution"]["mode"], "resume")

    def test_notebook_syntax(self):
        for p in Path(".").glob("*.ipynb"):
            for cell in json.loads(p.read_text())["cells"]:
                if cell["cell_type"] == "code":
                    ast.parse("".join(cell["source"]))

    def test_preserved_pointing_drift(self):
        from mobility import _angular_slot_drift
        # Irregular timestamps; direction turns to 90 degrees and then returns
        # within a single complete time slot. Endpoint-only drift would be zero.
        times = np.array([0., 3., 10.])
        sightlines = np.array([[1.,0.,0.],[0.,1.,0.],[1.,0.,0.]])
        maximum, mean = _angular_slot_drift(times, sightlines, 10)
        self.assertAlmostEqual(maximum, 90.)
        self.assertAlmostEqual(mean, 90.)


@unittest.skipUnless(importlib.util.find_spec("gurobipy"), "Gurobi not installed")
class GurobiChecks(unittest.TestCase):
    def setUp(self):
        import gurobipy as gp
        try:
            with gp.Env(empty=True) as env:
                env.setParam("OutputFlag", 0)
                env.start()
        except gp.GurobiError as exc:
            self.skipTest(f"Gurobi license unavailable: {exc}")

    def test_fixed_lp_and_milp(self):
        gss, haps, links, demands, syst, da, la = tiny_network()
        z = scarq_schedule(haps, links, demands, syst, da, la)
        for qkp, expected in [(True, 100.), (False, 20.)]:
            for mode in ("fixed","milp"):
                sol, served, stored, peak, metadata = offline(
                    gss, haps, links, demands, qkp, 2, da, la, syst=syst,
                    relax=False, Z=z if mode == "fixed" else None, mip_gap=0)
                self.assertEqual(metadata["status"], "optimal")
                self.assertAlmostEqual(served, expected, places=5)
                if mode == "milp":
                    self.assertTrue(all(abs(v-round(v)) < 1e-7 for v in sol["z"].values()))

    def test_archive_relaxation(self):
        gss, haps, links, demands, syst, da, la = tiny_network()
        sol, served, _, _, meta = offline(gss, haps, links, demands, True, 2,
                                           da, la, syst=syst, relax=True)
        self.assertEqual(meta["status"], "optimal")
        # Relaxation cannot serve more than requested or less than feasible MILP.
        self.assertAlmostEqual(served, 100., places=5)
        self.assertEqual(sol["o"], {})

    @unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("tqdm") and importlib.util.find_spec("filelock"), "PPO/runtime dependencies unavailable")
    def test_online_lp(self):
        from problems.online import _Scenario, _StateEncoder, online_sekret
        gss, haps, links, demands, syst, _, la = tiny_network()
        raw = (gss, haps, links, syst, la)
        scenario = _Scenario(raw, _StateEncoder(raw))
        served, pool = online_sekret(scenario, 0, np.array([1]), np.array([2.]), np.zeros(2))
        np.testing.assert_allclose(served, [2.])
        np.testing.assert_allclose(pool, [80.,80.])
        served, pool = online_sekret(scenario, 1, np.array([0]), np.array([8.]), pool)
        np.testing.assert_allclose(served, [8.])
        np.testing.assert_allclose(pool, [0.,0.])


@unittest.skipUnless(importlib.util.find_spec("filelock") and importlib.util.find_spec("tqdm"), "Resume dependencies unavailable")
class ResumeChecks(unittest.TestCase):
    def test_interruption_and_publication(self):
        from runs import simulation_run, saved_run
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            with self.assertRaises(KeyboardInterrupt):
                with simulation_run(root, "test", overrides={"seed": 1}) as (stage, writable):
                    self.assertTrue(writable)
                    (stage / "marker").write_text("completed case")
                    raise KeyboardInterrupt
            with simulation_run(root, "test", overrides={"seed": 1}) as (stage, writable):
                self.assertTrue(writable)
                self.assertEqual((stage / "marker").read_text(), "completed case")
            saved = saved_run(root, "test")
            with simulation_run(root, "test", overrides={"seed": 1}) as (stage, writable):
                self.assertEqual(stage, saved)
                self.assertFalse(writable)
            with self.assertRaises(KeyboardInterrupt):
                with simulation_run(root, "test", mode="redo", overrides={"seed": 2}) as (stage, writable):
                    raise KeyboardInterrupt
            self.assertEqual(saved_run(root, "test"), saved)
            with self.assertRaisesRegex(ValueError, "changed"):
                with simulation_run(root, "test", overrides={"seed": 3}):
                    pass

    def test_completed_evaluation_is_reused(self):
        from runs import saved_run, simulation_run
        with tempfile.TemporaryDirectory() as tmp:
            options = dict(overrides=dict(topologies=[1], weather=["Clear Sky"], mean_demands=[1]),
                           merge_evaluation=True, reuse_grid=True)
            with simulation_run(tmp, "scarq", **options) as (run, writable):
                self.assertTrue(writable)
                directory = run / "scarq" / "evaluation"
                directory.mkdir(parents=True)
                (directory / "reference_report.csv").write_text("result\nsolved\n")
                (directory / "runs.csv").write_text("status\noptimal\n")
            first = saved_run(tmp, "scarq")
            with simulation_run(tmp, "scarq", **options) as (run, writable):
                self.assertFalse(writable)
                self.assertEqual(first, run)
            options["reuse_grid"] = False
            with simulation_run(tmp, "scarq", **options) as (run, writable):
                self.assertTrue(writable)
                self.assertNotEqual(first, run)

    def test_evaluation_inputs_and_csv_resume(self):
        from jobs import evaluation_input, scenario_digest, EVAL_COLUMNS
        from runs import write_rows, read_rows, check_inputs
        gss, haps, links, _, syst, _, la = tiny_network()
        scenario = (gss, haps, links, syst, la)
        a, digest, requested = evaluation_input(scenario, 1.0, 42)
        _, digest2, requested2 = evaluation_input(scenario, 1.0, 42)
        self.assertEqual((digest, requested), (digest2, requested2))
        changed = la.copy()
        changed[0,0] = False
        self.assertNotEqual(scenario_digest(scenario), scenario_digest((gss, haps, links, syst, changed)))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "runs.csv"
            receipt = path.with_name("inputs.json")
            check_inputs(receipt, {"seed":42})
            with self.assertRaises(ValueError):
                check_inputs(receipt, {"seed":43})
            row = dict(topology=1, weather="Clear Sky", algorithm="mcrq", mean_kbps=1.0,
                       sample=1, served_keys=100., requested_keys=requested, stored_keys=0.,
                       peak_stored_keys=0., status="optimal", objective_bound=100.,
                       mip_gap=None, solver_message=None, input_sha256=digest,
                       slots=2, slot_seconds=10,demand_count=1, solver="gurobi", case_index=1)
            write_rows(path, EVAL_COLUMNS, [row, dict(row, sample=2)])
            saved = list(read_rows(path, EVAL_COLUMNS))
            self.assertEqual([item["sample"] for item in saved], [1, 2])
            self.assertEqual(saved[0]["input_sha256"], digest)

    def test_offline_job_resume(self):
        from unittest.mock import patch
        from jobs import run_offline_experiments
        gss, haps, links, _, syst, _, la = tiny_network()
        scenario = {(1, "Clear Sky"): (gss, haps, links, syst, la)}
        seen = []
        def fake_solver(gss, haps, links, demands, *args, **kwargs):
            seen.append([tuple(d.K_REQ) for d in demands])
            return None, 1., 0., 0., dict(status="optimal", mip_gap=None,
                                          objective_bound=1., solver_message=None)
        with tempfile.TemporaryDirectory() as d, patch("problems.offline.offline", side_effect=fake_solver):
            kwargs = dict(output_dir=d, workers=1, mcr_samples=3, progress=False, run_optimal=True, run_relaxed=False)
            first = run_offline_experiments(scenario, [1.0], **kwargs)
            self.assertEqual(len(first), 5)  # MILP, SCAR-Q, three MCR-Q samples
            self.assertEqual(len(seen), 5)
            self.assertTrue(all(x == seen[0] for x in seen))
            self.assertEqual(len({r["input_sha256"] for r in first}), 1)
            second = run_offline_experiments(scenario, [1.0], **kwargs)
            self.assertEqual(first, second)
            self.assertEqual(len(seen), 5)  # no completed solve rerun

    def test_no_incumbent_not_committed(self):
        from unittest.mock import patch
        from jobs import run_offline_experiments
        gss, haps, links, _, syst, _, la = tiny_network()
        scenario = {(1, "Clear Sky"): (gss, haps, links, syst, la)}
        meta = dict(status="time_limit", mip_gap=None, objective_bound=None,
                    solver_message="Gurobi status=9, solutions=0")
        good = dict(status="optimal", mip_gap=0., objective_bound=1.,
                    solver_message="Gurobi status=2, solutions=1")
        with tempfile.TemporaryDirectory() as d:
            kwargs = dict(output_dir=d, workers=1, progress=False, run_optimal=True,
                          run_relaxed=False, run_scarq=False, run_mcrq=False, failure_mode="stop")
            with patch("problems.offline.offline", return_value=(None, None, None, None, meta)) as solve:
                with self.assertRaisesRegex(RuntimeError, "solutions=0"):
                    run_offline_experiments(scenario, [1.0, 2.0], **kwargs)
                self.assertEqual(solve.call_count, 1)
            results = Path(d) / "optimal" / "evaluation"
            self.assertTrue((results / "failed_case.csv").exists())
            with patch("problems.offline.offline", return_value=(None, 1., 0., 0., good)) as solve:
                rows = run_offline_experiments(scenario, [1.0, 2.0], **kwargs)
                self.assertEqual(solve.call_count, 2)
                self.assertEqual(len(rows), 2)
            self.assertFalse((results / "failed_case.csv").exists())


if __name__ == "__main__":
    unittest.main()
