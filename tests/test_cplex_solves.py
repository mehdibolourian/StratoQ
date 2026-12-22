"""Optional actual tiny CPLEX solves; skip when the corresponding solver is unavailable."""
import importlib.util
import unittest

from test_stratoq import tiny_network
from problems.offline import offline, scarq_schedule, fixed_path_qkp_totals


@unittest.skipUnless(importlib.util.find_spec("cplex") and importlib.util.find_spec("docplex"),
                     "CPLEX and DOcplex are not installed")
class CplexSolverTests(unittest.TestCase):
    def test_offline_lp_milp_and_relaxation(self):
        gss,haps,links,demands,syst,da,la=tiny_network()
        Z=scarq_schedule(haps,links,demands,syst,da,la)
        for relax,fixed in [(False,Z),(False,None),(True,None)]:
            _, served, _, _, meta=offline(gss,haps,links,demands,True,2,da,la,syst=syst,
                                            relax=relax,Z=fixed,mip_gap=0,solver="cplex")
            self.assertEqual(meta["status"],"optimal")
            self.assertAlmostEqual(served,100.,places=4)

    @unittest.skipUnless(importlib.util.find_spec("gurobipy"),"Gurobi not installed")
    def test_same_fixed_path_objective(self):
        caps=[[100.,100.],[10.,10.]]
        requests=[[50.,100.]]
        g=list(fixed_path_qkp_totals(caps,requests,slot_seconds=10,solver="gurobi"))
        c=list(fixed_path_qkp_totals(caps,requests,slot_seconds=10,solver="cplex"))
        self.assertAlmostEqual(g[0][1],c[0][1],places=5)


if __name__=="__main__":
    unittest.main()
