"""Offline reference independence, numerical consistency and slot alignment."""
import csv
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from test_stratoq import tiny_network


class Policy:
    def __init__(self, pick):
        self.pick = pick
        self.states = []

    def act(self, state, mask, generator):
        self.states.append(state.copy())
        return np.array([self.pick]), 0., 0.


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires PPO")
class OfflineGuidance(unittest.TestCase):
    def setUp(self):
        from problems import online, references
        from jobs import scenario_digest
        self.o, self.refs = online, references
        g, h, links, self.demands, syst, _, active = tiny_network()
        self.raw = g, h, links, syst, active
        self.s = online._Scenario(self.raw, online._StateEncoder(self.raw))
        self.s.scenario_hash = scenario_digest(self.raw)
        self.active = np.ones(1, bool)
        self.rates = np.array([[2.], [8.]])
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def episode(self, agent, name="trace.csv", **kwargs):
        return self.o._run_episode(agent, self.s, 1., self.active, np.random.default_rng(42),
            generator=True, references=True, demands=self.demands, samples=2,
            output_dir=self.root, slot_file=name, **kwargs)

    def test_precompute_mean_alignment_and_inventory_independence(self):
        events = []
        def fake(trace, label):
            events.append(label)
            return ({"r_h": {(0,t): v for t,v in enumerate(trace)}},
                    10*sum(trace), 0, 0, {"status":"optimal"})
        def lp(s,t,choice,req,stored,**kw):
            events.append("policy")
            return choice[0]*req, stored + choice[0]
        with patch.object(self.refs, "offline_scarq_policy", side_effect=lambda *a,**k: fake([2.,0.],"S")), \
             patch.object(self.refs, "offline_mcrq_policy", side_effect=lambda *a,**k:
                          fake([0.,8.] if len(events)==1 else [2.,4.],"M")), \
             patch.object(self.o,"online_sekret",lp), patch.dict(self.o._TRAINING,
                           save_slot_traces=True, cache_references=True, reward_epsilon=0.):
            rollout, first = self.episode(Policy(1))
            _, other = self.episode(Policy(0), "other.csv")
            self.assertEqual(events, ["S","M","M","policy","policy","policy","policy"])
            self.assertEqual(first["scarq_reference_keys"],20.)
            self.assertEqual(first["mcrq_reference_keys"],70.)
            self.assertEqual(first["gap_best_pp"],30.)
            self.assertEqual(other["gap_best_pp"],-70.)
            self.assertAlmostEqual(sum(step[-1] for step in rollout),first["reward"])
            with (self.root/"trace.csv").open() as f:
                rows=list(csv.DictReader(f))
            self.assertEqual([float(r["mcrq_mean_bits"]) for r in rows],[10.,60.])
            self.assertEqual([r["result"] for r in rows],["tie","win"])
            self.assertAlmostEqual(sum(float(r["reward"]) for r in rows),first["reward"])
            self.assertEqual(float(rows[0]["raw_reward"]),0.)
            self.assertAlmostEqual(float(rows[1]["raw_reward"]),
                self.o._reward(self.rates[1],self.rates[1],np.array([0.]),np.array([6.])))

    def test_future_reference_changes_do_not_enter_agent(self):
        def lp(s,t,choice,req,stored,**kw):
            return req,stored
        p,q=Policy(1),Policy(1)
        with patch.object(self.o,"online_sekret",lp), patch.object(self.o,"offline_traces") as ref:
            ref.return_value=(self.rates,self.rates,False)
            self.episode(p)
            future=self.rates.copy()
            future[-1]=0.
            ref.return_value=(future,future,False)
            self.episode(q)
            np.testing.assert_array_equal(p.states,q.states)
            ref.reset_mock()
            self.o._run_episode(p,self.s,1.,self.active,np.random.default_rng(0),demands=self.demands)
            ref.assert_not_called()

    def test_incomplete_group_aborts_before_action_and_cache(self):
        good=({"r_h":{(0,0):2.,(0,1):8.}},100.,0.,0.,{"status":"optimal"})
        bad=(None,None,None,None,{"status":"time_limit"})
        with patch.object(self.refs,"offline_scarq_policy",return_value=good), \
             patch.object(self.refs,"offline_mcrq_policy",side_effect=[good,bad]):
            agent=Mock()
            with self.assertRaisesRegex(RuntimeError,"MCR-Q 2/2"):
                self.episode(agent)
            agent.act.assert_not_called()
            self.assertFalse(list(self.root.rglob("*.npz")))

    def test_cache_identity_and_mask(self):
        def solve(*args,**kwargs):
            mask=args[5]
            values=np.array(args[3][0].K_REQ)*mask[0]
            return ({"r_h":{(0,t):v for t,v in enumerate(values)}},
                    sum(values)*10,0.,0.,{"status":"optimal"})
        def call(active=True,seed=42,n=2,solver="gurobi"):
            rates=np.array([self.demands[0].K_REQ]).T*active
            return self.refs.offline_traces(self.s,self.demands,np.array([active]),rates,seed,n,solver,self.root)
        with patch.object(self.refs,"offline_scarq_policy",side_effect=solve), \
             patch.object(self.refs,"offline_mcrq_policy",side_effect=solve):
            self.assertFalse(call()[2])
            self.assertTrue(call()[2])
            self.assertFalse(call(n=1)[2])
            self.assertFalse(call(solver="cplex")[2])
            self.assertFalse(call(seed=9)[2])
            a,b,hit=call(active=False)
            self.assertFalse(hit)
            self.assertEqual(a.sum()+b.sum(),0.)
            self.demands[0].K_REQ[0]=0.
            self.assertFalse(call()[2])

    def test_pooled_gap_uses_whole_episode_totals(self):
        rows=[dict(episode=1,policy=1,served_keys=6,requested_keys=10,reward=-1,
                   scarq_reference_keys=s,mcrq_reference_keys=m) for s,m in [(10,0),(0,10)]]
        self.assertEqual(self.o._validation_summary(rows,None)["gap_best_pp"],10.)

    def check_solver(self,solver):
        import jobs
        d,digest,_=jobs.evaluation_input(self.raw,.01,42)
        rates=np.array([v.K_REQ for v in d]).T
        self.assertEqual(self.refs.input_digest(self.s.scenario_hash,rates),digest)
        a,b,_=self.refs.offline_traces(self.s,d,self.active,rates,42,3,solver)
        for method,n,trace in [("scarq",1,a),("mcrq",3,b)]:
            rows=jobs.offline_case(((1,"Clear Sky"),self.raw,.01,method,n,42,60,.01,self.s.scenario_hash,solver))
            self.assertEqual(len(rows),n)
            self.assertAlmostEqual(trace.sum()*10,np.mean([r["served_keys"] for r in rows]))
        # A policy that idles cannot remove either heuristic's stored keys in slot 1.
        _,metrics=self.episode(Policy(0),solver=solver)
        self.assertEqual(metrics["served_keys"],0.)
        self.assertAlmostEqual(metrics["scarq_reference_keys"],100.)
        self.assertAlmostEqual(metrics["mcrq_reference_keys"],100.)

    @unittest.skipUnless(importlib.util.find_spec("gurobipy"), "Gurobi unavailable")
    def test_gurobi(self):
        self.check_solver("gurobi")

    @unittest.skipUnless(all(importlib.util.find_spec(n) for n in ("cplex","docplex")), "CPLEX unavailable")
    def test_cplex(self):
        self.check_solver("cplex")
