"""Recovery parity for baselines and frozen-policy evaluation."""
import csv
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from jobs import evaluate_stratoq, run_offline_experiments, EVAL_COLUMNS
from problems.solver_status import OnlineSolveFailure
from runs import read_rows
from test_reference_recovery import KEY, scenario, solver as fake_solve


class SharedRecovery(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.calls = []

    def offline(self, algorithm, **options):
        return run_offline_experiments(
            {KEY: scenario()}, [1., 2., 3., 4.], run_optimal=False, run_relaxed=False,
            run_scarq=algorithm == "scarq", run_mcrq=algorithm == "mcrq", mcr_samples=3,
            output_dir=self.root, workers=1, progress=False, **options)

    def fake(self, job, fail=()):
        self.calls.append((job[2], job[1][3].THETA, job[-1]))
        row = fake_solve(job, set())[0]
        rows = [dict(row, sample=i, served_keys=row["requested_keys"] * i / 10)
                for i in range(1, job[4]+1)]
        if (job[2], job[1][3].THETA) in fail:
            n = min(2, len(rows))
            rows = rows[:n]
            rows[-1].update(status="time_limit", served_keys=None, stored_keys=None, peak_stored_keys=None)
        return rows

    def report(self, algorithm):
        with (self.root/algorithm/"evaluation"/"reference_report.csv").open() as stream:
            return {float(r["mean_kbps"]): r for r in csv.DictReader(stream)}

    def test_partial_mcrq_group_is_never_a_sample_average(self):
        with patch("jobs.offline_case", side_effect=lambda job: self.fake(job, {(2.,60)})):
            rows = self.offline("mcrq")
        self.assertEqual(len(rows), 12)
        missing = [r for r in rows if r["mean_kbps"] == 2.]
        self.assertEqual([r["sample"] for r in missing], [1,2,3])
        self.assertTrue(all(r["status"]=="skipped" and r["served_keys"] is None for r in missing))
        report = self.report("mcrq")
        self.assertEqual(report[2.]["result"], "interpolated")
        self.assertEqual(report[2.]["base_samples"], "2")
        self.assertEqual(report[2.]["accepted_samples"], "0")
        self.assertAlmostEqual(float(report[2.]["served_keys"]),
                               (float(report[1.]["served_keys"]) + float(report[3.]["served_keys"]))/2)
        self.assertEqual(report[2.]["stored_keys"], "")
        attempts = list(read_rows(self.root/"mcrq"/"evaluation"/"reference_attempts.csv", EVAL_COLUMNS))
        self.assertEqual(len(attempts), 11)
        self.calls.clear()
        with patch("jobs.offline_case", side_effect=self.fake):
            rows = self.offline("mcrq", solver="cplex", case_range=(2,2))
        self.assertEqual(self.calls, [(2.,60,"cplex")])
        self.assertEqual(len(rows),12)
        self.assertTrue(all(r["solver"]==("cplex" if r["case_index"]==2 else "gurobi") for r in rows))

    def test_range_policy_switch_preserves_outside_interpolation(self):
        with patch("jobs.offline_case", side_effect=lambda job: self.fake(job, {(2.,60)})):
            self.offline("scarq")
        self.assertEqual(self.report("scarq")[2.]["result"], "interpolated")
        with patch("jobs.offline_case", side_effect=self.fake):
            self.offline("scarq", case_range=(4,4), overwrite=True, failure_mode="skip")
        self.assertEqual(self.report("scarq")[2.]["result"], "interpolated")

    def test_mcrq_larger_slot_requires_all_samples(self):
        with patch("jobs.offline_case", side_effect=lambda job: self.fake(job, {(2.,60),(2.,120)})):
            self.offline("mcrq", failure_mode="larger_slots", retry_slot_minutes=[2,4],
                         retry_scenario=lambda key, seconds, horizon: scenario(seconds))
        report = self.report("mcrq")
        self.assertEqual(report[2.]["result"], "larger_slot")
        self.assertEqual(report[2.]["solution_slot_seconds"], "240")
        self.assertEqual(report[2.]["accepted_samples"], "3")

    def test_prior_baseline_csv_without_journal_is_reused(self):
        with patch("jobs.offline_case", side_effect=self.fake):
            original = self.offline("scarq")
        directory = self.root/"scarq"/"evaluation"
        (directory/"reference_attempts.csv").unlink()
        (directory/"reference_report.csv").unlink()
        (directory/"reference_report.log").unlink()
        with patch("jobs.offline_case") as solve:
            self.assertEqual(self.offline("scarq"), original)
            solve.assert_not_called()

    def test_stratoq_typed_failure_recovery_and_range_update(self):
        agent = SimpleNamespace(
            model=SimpleNamespace(eval=lambda: None, state_dict=lambda: {}),
            encoder=SimpleNamespace(signature=lambda: ("test",)),
        )

        def prepare(raw, encoder):
            return SimpleNamespace(steps=len(raw[3].T), slot_seconds=raw[3].THETA, demand_count=1)

        def evaluate(agent, prepared, mean, active, rng, *, demands, solver, time_limit):
            self.calls.append((mean, prepared.slot_seconds, solver))
            self.assertIsNotNone(time_limit)
            if mean == 2. and prepared.slot_seconds == 60 and solver == "gurobi":
                raise OnlineSolveFailure("time_limit", "test slot deadline")
            requested = float(sum(demands[0].K_REQ)*prepared.slot_seconds)
            return [], dict(served_keys=requested/2, requested_keys=requested,
                            stored_keys=0., peak_stored_keys=0.)

        module = SimpleNamespace(_Scenario=prepare, _run_episode=evaluate)
        def run(**options):
            return evaluate_stratoq(agent, {KEY:scenario()}, [1.,2.,3.,4.],
                                    output_dir=self.root/"stratoq"/"evaluation", progress=False, **options)

        with patch.dict(sys.modules, {"problems.online":module}):
            rows = run()
            self.assertEqual(self.report("stratoq")[2.]["result"],"interpolated")
            self.assertEqual(rows[1]["status"],"skipped")
            rows = run(failure_mode="larger_slots", retry_slot_minutes=[2],
                       retry_scenario=lambda key,seconds,horizon:scenario(seconds))
            self.assertEqual(self.report("stratoq")[2.]["result"],"larger_slot")
            self.calls.clear()
            rows = run(solver="cplex", case_range=(2,2), overwrite=False)
            self.assertEqual(self.calls,[(2.,60,"cplex")])
            self.assertTrue(all(r["status"]=="ok" for r in rows))
            self.assertEqual([r["solver"] for r in rows],["gurobi","cplex","gurobi","gurobi"])
            with patch.object(module, "_run_episode", side_effect=RuntimeError("license problem")):
                with self.assertRaisesRegex(RuntimeError,"license problem"):
                    run(case_range=(1,1), overwrite=True)


if __name__ == "__main__":
    unittest.main()
