"""Case numbering, mixed solvers, exact replacement, and snapshot safety."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from jobs import run_offline_experiments, EVAL_COLUMNS
from runs import read_rows, simulation_run, saved_run
from test_reference_recovery import scenario, solver as fake_solve, KEY


class RangeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.calls = []

    def fake(self, job, failures=()):
        self.calls.append((job[2], job[-1]))
        rows = fake_solve(job, failures)
        # All MCR-Q samples belong to the same global case.
        return [dict(rows[0], sample=i) for i in range(1, job[4]+1)]

    def evaluate(self, algorithm="relaxed", **kwargs):
        return run_offline_experiments(
            {KEY: scenario()}, [1., 2., 3., 4.], run_optimal=False,
            run_relaxed=algorithm=="relaxed", run_scarq=algorithm=="scarq", run_mcrq=algorithm=="mcrq",
            output_dir=self.root, workers=1, mcr_samples=3, progress=False, **kwargs)

    def test_disjoint_ranges_merge_and_overwrite_inclusive(self):
        with patch("jobs.offline_case", side_effect=self.fake):
            rows = self.evaluate(case_range=(2,3), solver="gurobi")
            self.assertEqual([r["case_index"] for r in rows], [2,3])
            self.assertEqual(self.calls, [(2.,"gurobi"),(3.,"gurobi")])
            rows = self.evaluate(case_range=(1,4), solver="cplex")
            self.assertEqual([r["solver"] for r in rows], ["cplex","gurobi","gurobi","cplex"])
            self.assertEqual(self.calls[-2:], [(1.,"cplex"),(4.,"cplex")])
            rows = self.evaluate(case_range=(2,3), solver="cplex", overwrite=True)
            self.assertEqual([r["solver"] for r in rows], ["cplex"]*4)
            self.assertEqual(self.calls[-2:], [(2.,"cplex"),(3.,"cplex")])
            self.assertEqual(len(rows),4)

    def test_retry_only_failed_case_with_other_solver(self):
        with patch("jobs.offline_case", side_effect=lambda job: self.fake(job, {(2.,60)})):
            rows = self.evaluate(solver="gurobi")
            self.assertEqual(rows[1]["status"], "skipped")
        with patch("jobs.offline_case", side_effect=self.fake):
            rows = self.evaluate(case_range=(2,2), solver="cplex")
        self.assertEqual(self.calls[-1], (2.,"cplex"))
        self.assertEqual([r["solver"] for r in rows], ["gurobi","cplex","gurobi","gurobi"])
        self.assertTrue(all(r["status"]=="optimal" for r in rows))

    def test_mcrq_case_replacement_keeps_all_samples(self):
        with patch("jobs.offline_case", side_effect=self.fake):
            rows = self.evaluate("mcrq", case_range=(1,4))
            self.assertEqual(len(rows),12)
            rows = self.evaluate("mcrq", case_range=(2,2), solver="cplex", overwrite=True)
            self.assertEqual(len(rows),12)
            self.assertEqual({r["sample"] for r in rows if r["case_index"]==2}, {1,2,3})
            self.assertTrue(all(r["solver"]==("cplex" if r["case_index"]==2 else "gurobi") for r in rows))

    def test_interrupted_overwrite_resumes(self):
        with patch("jobs.offline_case", side_effect=self.fake):
            self.evaluate()
        def interrupted(job):
            if job[2]==3.:
                raise KeyboardInterrupt
            return self.fake(job)
        with patch("jobs.offline_case", side_effect=interrupted):
            with self.assertRaises(KeyboardInterrupt):
                self.evaluate(case_range=(2,4), solver="cplex", overwrite=True)
        self.calls.clear()
        with patch("jobs.offline_case", side_effect=self.fake):
            rows=self.evaluate(case_range=(2,4), solver="cplex", overwrite=True)
        self.assertEqual(self.calls, [(3.,"cplex"),(4.,"cplex")])
        self.assertEqual([r["solver"] for r in rows],["gurobi","cplex","cplex","cplex"])

    def test_legacy_rows_and_range_bounds(self):
        with patch("jobs.offline_case", side_effect=self.fake):
            self.evaluate()
        path=self.root/"relaxed"/"evaluation"/"runs.csv"
        old=path.read_text().splitlines()
        path.write_text("\n".join(line.rsplit(",",2)[0] for line in old)+"\n")
        rows=list(read_rows(path,EVAL_COLUMNS))
        self.assertEqual(len(rows),4)
        self.assertTrue(all(r["solver"]=="gurobi" for r in rows))
        with self.assertRaises(ValueError):
            self.evaluate(case_range=(0,1))

    def test_published_snapshot_is_immutable_and_incrementally_copied(self):
        with simulation_run(self.root,"test",overrides={"grid":[1,2]}) as (directory,writable):
            (directory/"data.txt").write_text("first")
        original=saved_run(self.root,"test")
        with simulation_run(self.root,"test",overrides={"grid":[1,2]},merge_evaluation=True) as (directory,writable):
            self.assertTrue(writable)
            self.assertEqual((directory/"data.txt").read_text(),"first")
            (directory/"data.txt").write_text("updated")
        self.assertEqual((original/"data.txt").read_text(),"first")
        self.assertEqual((saved_run(self.root,"test")/"data.txt").read_text(),"updated")
        with self.assertRaises(ValueError):
            with simulation_run(self.root,"test",overrides={"grid":[2,3]},merge_evaluation=True):
                pass


if __name__ == "__main__":
    unittest.main()
