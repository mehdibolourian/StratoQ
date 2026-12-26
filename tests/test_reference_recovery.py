"""Recovery tests using deterministic solver results; no Gurobi license needed."""
import csv
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from data import gs, hap, link, system
from jobs import run_offline_experiments, evaluation_input, EVAL_COLUMNS
from runs import read_rows


KEY = (1, "Clear Sky")


def scenario(seconds=60):
    n = 240 // seconds
    g = [gs(279., 48., 1, 1, 1e9, "A"), gs(279.1, 48.1, 1, 1, 1e9, "B")]
    h = [hap([279.05]*n, [48.05]*n, [25.]*n, 1, 1, 1e9, "H")]
    links = [link(g[0], h[0], [1]*n, [(0,0,0)]*n, [10.]*n)]
    return g, h, links, system(range(n), seconds), np.ones((1,n), bool)


def solver(job, failures):
    key, raw, mean, algorithm, samples, seed, _, _, digest, *backend = job
    demands, input_hash, requested = evaluation_input(raw, mean, seed, digest)
    syst = raw[3]
    fail = (mean, syst.THETA) in failures
    return [dict(topology=key[0], weather=key[1], algorithm=algorithm, mean_kbps=mean,
                 sample=1, served_keys=None if fail else requested/2, requested_keys=requested,
                 stored_keys=None if fail else 0., peak_stored_keys=None if fail else 0.,
                 status="suboptimal" if fail else "optimal", objective_bound=None if fail else requested/2,
                 mip_gap=None, solver_message="test", input_sha256=input_hash,
                 slots=len(syst.T), slot_seconds=syst.THETA, demand_count=len(demands))]


class ReferenceRecovery(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.folder = self.root / "relaxed" / "evaluation"

    def run_sweep(self, mode, **options):
        return run_offline_experiments(
            {KEY: scenario()}, [1., 2., 3., 4.], run_optimal=False, run_relaxed=True,
            run_scarq=False, run_mcrq=False, output_dir=self.root, progress=False,
            failure_mode=mode, retry_slot_minutes=[2, 3, 4], **options)

    def report(self):
        with (self.folder / "reference_report.csv").open() as stream:
            return {float(row["mean_kbps"]): row for row in csv.DictReader(stream)}

    def test_interpolate_internal_only_and_resume(self):
        with patch("jobs.offline_case", side_effect=lambda job: solver(job, {(2.,60), (4.,60)})) as solve:
            rows = self.run_sweep("interpolate")
            self.assertEqual(solve.call_count, 4)
            self.assertIsNone(rows[1]["served_keys"])
            self.assertEqual(rows[1]["status"], "skipped")
            report = self.report()
            self.assertEqual(report[2.]["result"], "interpolated")
            self.assertEqual(report[2.]["left_neighbor_kbps"], "1.0")
            self.assertEqual(report[2.]["right_neighbor_kbps"], "3.0")
            self.assertEqual(report[2.]["stored_keys"], "")
            self.assertEqual(report[4.]["result"], "skipped")
            self.assertEqual(self.run_sweep("interpolate"), rows)
            self.assertEqual(solve.call_count, 4)

    def test_retry_larger_slots_only_until_success(self):
        failures = {(2.,60), (2.,120), (4.,60), (4.,120), (4.,240)}
        with patch("jobs.offline_case", side_effect=lambda job: solver(job, failures)) as solve:
            self.run_sweep("larger_slots", retry_scenario=lambda key, seconds, horizon: scenario(seconds))
            self.assertEqual(solve.call_count, 8)
            report = self.report()
            self.assertEqual(report[2.]["result"], "larger_slot")
            self.assertEqual(report[2.]["solution_slot_seconds"], "240")
            self.assertEqual(report[2.]["attempts"], "60s:gurobi:suboptimal; 120s:gurobi:suboptimal; 240s:gurobi:optimal")
            self.assertEqual(report[4.]["result"], "skipped")
            self.assertEqual(len(list(read_rows(self.folder/"reference_attempts.csv", EVAL_COLUMNS))), 8)
            self.assertEqual(len(list(read_rows(self.folder/"runs.csv", EVAL_COLUMNS))), 4)
            self.run_sweep("larger_slots", retry_scenario=lambda key, seconds, horizon: scenario(seconds))
            self.assertEqual(solve.call_count, 8)

    def test_interrupt_resumes_without_repeating_solves(self):
        def interrupt(job):
            if job[2] == 3.:
                raise KeyboardInterrupt
            return solver(job, {(2.,60)})
        with patch("jobs.offline_case", side_effect=interrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.run_sweep("interpolate")
        with patch("jobs.offline_case", side_effect=lambda job: solver(job, set())) as solve:
            self.run_sweep("interpolate")
            self.assertEqual(solve.call_count, 2)
            self.assertEqual(self.report()[2.]["result"], "interpolated")

    def test_stop_policy_and_recovery_switch(self):
        with patch("jobs.offline_case", side_effect=lambda job: solver(job, {(2.,60)})):
            with self.assertRaises(RuntimeError):
                self.run_sweep("stop")
        with patch("jobs.offline_case", side_effect=lambda job: solver(job, set())) as solve:
            self.run_sweep("skip")
            self.assertEqual(solve.call_count, 2)
            self.assertEqual(self.report()[2.]["result"], "skipped")

    def test_baseline_explicit_stop_on_failure(self):
        with patch("jobs.offline_case", side_effect=lambda job: solver(job, {(2.,60)})):
            with self.assertRaises(RuntimeError):
                run_offline_experiments({KEY: scenario()}, [1.,2.], run_optimal=False,
                                        run_relaxed=False, run_scarq=True, run_mcrq=False,
                                        output_dir=self.root, workers=1, progress=False,
                                        failure_mode="stop")
        self.assertFalse((self.root/"scarq"/"evaluation"/"reference_report.csv").exists())

    def test_plot_with_estimated_point(self):
        from plot import plot_stratoq_evaluation
        import pandas as pd
        with patch("jobs.offline_case", side_effect=lambda job: solver(job, {(2.,60)})):
            rows = self.run_sweep("interpolate")
        files = plot_stratoq_evaluation(rows, recovery_rows=pd.read_csv(self.folder/"reference_report.csv"),
                                       output_dir=self.root/"figures", show=False)
        self.assertEqual(len(files), 1)
        self.assertTrue(Path(files[0]).is_file())


if __name__ == "__main__":
    unittest.main()
