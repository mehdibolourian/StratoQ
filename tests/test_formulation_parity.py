"""Compare the actual offline model-building blocks without any solver license."""
from collections import Counter
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from test_stratoq import tiny_network
from problems import offline as gurobi_formulation
from problems import offline_cplex as cplex_formulation


class Expr:
    def __init__(self, coeff=None, const=0):
        self.coeff = coeff or {}
        self.const = float(const)

    @staticmethod
    def as_expr(value):
        return value if isinstance(value, Expr) else Expr(const=value)

    def __add__(self, other):
        other = self.as_expr(other)
        coeff = dict(self.coeff)
        for name, value in other.coeff.items():
            coeff[name] = coeff.get(name, 0) + value
        return Expr(coeff, self.const + other.const)

    __radd__ = __add__

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + -self.as_expr(other)

    def __rsub__(self, other):
        return self.as_expr(other) - self

    def __mul__(self, value):
        return Expr({k:v*value for k,v in self.coeff.items()}, self.const*value)

    __rmul__ = __mul__

    def signature(self):
        return tuple(sorted((k,float(v)) for k,v in self.coeff.items() if v)), self.const

    def __le__(self, other):
        return ("<=", (self-other).signature())

    def __ge__(self, other):
        return (">=", (self-other).signature())

    def __eq__(self, other):
        return ("==", (self-other).signature())


class Var(Expr):
    def __init__(self, name, lb, ub, vtype):
        super().__init__({name:1})
        self.lb, self.ub, self.vtype = lb, ub, vtype


class CapturedModel:
    infinity = float("inf")
    Status, SolCount, IsMIP, Runtime = 9, 0, False, 0.
    def __init__(self):
        self.Params = SimpleNamespace()
        self.variables = {}
        self.constraints = []
        self.objectives = []
    def __enter__(self):
        return self
    def __exit__(self, *args):
        return False
    def addVar(self, lb=0, ub=float("inf"), vtype="C", name=None):
        if vtype=="B":
            ub=min(1,ub)
        variable = Var(name,lb,ub,vtype)
        self.variables[name]=variable
        return variable
    def continuous_var(self, lb=0, ub=float("inf"), name=None):
        return self.addVar(lb,ub,"C",name)
    def binary_var(self, name=None):
        return self.addVar(0,1,"B",name)
    def addConstrs(self, constraints, **kwargs):
        self.constraints.extend(constraints)
    add_constraints=addConstrs
    @staticmethod
    def sum(values):
        return sum(values,Expr())
    def setObjective(self, expr, sense):
        self.objectives.append(expr.signature())
    def maximize(self, expr):
        self.setObjective(expr,None)
    def setObjectiveN(self, expr, index, priority, abstol, reltol, name):
        self.objectives.append((priority,abstol,reltol,expr.signature()))
    def set_multi_objective(self, sense, exprs, priorities, abstols, reltols, names):
        for index,(expr,priority,abstol,reltol,name) in enumerate(zip(exprs,priorities,abstols,reltols,names)):
            self.setObjectiveN(expr,index,priority,abstol,reltol,name)
    def update(self):
        pass
    def optimize(self):
        pass
    def solve(self, **kwargs):
        return None
    @property
    def NumVars(self):
        return len(self.variables)
    @property
    def NumConstrs(self):
        return len(self.constraints)
    def signature(self):
        return ({k:(v.lb,v.ub,v.vtype) for k,v in self.variables.items()},
                Counter(self.constraints), self.objectives)


class FormulationParity(unittest.TestCase):
    def test_offline_models_have_same_variables_constraints_and_objectives(self):
        gss,haps,links,demands,syst,da,la=tiny_network()
        # Include inactive slots to verify the binary and continuous bounds.
        la[0,1]=False
        gp=SimpleNamespace(GRB=SimpleNamespace(BINARY="B",CONTINUOUS="C",INFINITY=float("inf"),MAXIMIZE=-1),
                           quicksum=CapturedModel.sum)
        fixed=np.zeros((len(links),len(demands),len(syst.T)),dtype=int)
        fixed[:,0,0]=1
        for problem in (1,2):
            for relax,z in [(True,None),(False,None),(False,fixed)]:
                for qkp in (False,True):
                    with self.subTest(problem=problem,relax=relax,fixed=z is not None,qkp=qkp):
                        gm,cm=CapturedModel(),CapturedModel()
                        with patch.object(gurobi_formulation,"gurobi_api",return_value=gp), \
                             patch.object(gurobi_formulation,"gurobi_model",return_value=gm), \
                             patch.object(gurobi_formulation,"gurobi_status",return_value="time_limit"), \
                             patch.dict(gurobi_formulation._OFFLINE,{"mip_start":False,"solver_log":False}):
                            gurobi_formulation.offline(gss,haps,links,demands,qkp,problem,da,la,
                                                       syst=syst,relax=relax,Z=z,solver="gurobi")
                        with patch.object(cplex_formulation,"cplex_model",return_value=cm), \
                             patch.object(cplex_formulation,"configure_cplex"), \
                             patch.object(cplex_formulation,"cplex_metadata",return_value={"status":"time_limit"}), \
                             patch.dict(cplex_formulation._OFFLINE,{"mip_start":False,"solver_log":False}), \
                             patch.dict("sys.modules",{"docplex.mp.constants":SimpleNamespace(WriteLevel=object())}):
                            gurobi_formulation.offline(gss,haps,links,demands,qkp,problem,da,la,
                                                       syst=syst,relax=relax,Z=z,solver="cplex")
                        self.assertEqual(gm.signature(),cm.signature())


if __name__=="__main__":
    unittest.main()
