"""Create Gurobi models with one environment per process and solver thread."""

from os import getpid
from threading import local


_ENVIRONMENT = local()


def gurobi_api():
    try:
        import gurobipy as gp
    except ImportError as exc:
        raise RuntimeError("Install gurobipy in the notebook kernel to run the Gurobi models.") from exc
    return gp


def gurobi_model(gp, name, *, threads=1):
    pid = getpid()
    if getattr(_ENVIRONMENT, "pid", None) != pid:
        env = gp.Env(empty=True)
        try:
            env.setParam("OutputFlag", 0)
            env.start()
        except BaseException:
            env.dispose()
            raise
        _ENVIRONMENT.env = env
        _ENVIRONMENT.pid = pid
    model = gp.Model(name, env=_ENVIRONMENT.env)
    if threads is not None:
        model.Params.Threads = threads
    return model


def gurobi_status(grb, status):
    return {
        grb.OPTIMAL: "optimal",
        grb.TIME_LIMIT: "time_limit",
        grb.INFEASIBLE: "infeasible",
        grb.INF_OR_UNBD: "infeasible_or_unbounded",
        grb.UNBOUNDED: "unbounded",
        grb.INTERRUPTED: "interrupted",
        grb.SUBOPTIMAL: "suboptimal",
        grb.NUMERIC: "numerical_error",
    }.get(status, f"status_{status}")
