"""Exact solver: the best possible plan, from OR-Tools. Meant for samples of about 2,000 customers.

maximize    sum (v - c) x
subject to  sum c x <= budget,  at most one level per customer,  x is 0 or 1
"""

from __future__ import annotations

import numpy as np

from engine.optimize.economics import Economics
from engine.optimize.lagrangian import Solution


def solve_exact(
    e: Economics,
    budget: float,
    *,
    allowed: np.ndarray | None = None,
    max_contacts: int | None = None,
    seconds: float = 30,
) -> Solution:
    from ortools.linear_solver import pywraplp

    solver = pywraplp.Solver.CreateSolver("SCIP")
    solver.SetTimeLimit(int(seconds * 1000))
    parameters = pywraplp.MPSolverParameters()
    parameters.SetDoubleParam(pywraplp.MPSolverParameters.RELATIVE_MIP_GAP, 1e-7)
    profit = e.profit
    options = (profit > 0) if allowed is None else (profit > 0) & allowed  # others never help
    x = {(int(i), int(j)): solver.BoolVar("") for i, j in np.argwhere(options)}
    by_customer: dict[int, list] = {}
    for (i, _), variable in x.items():
        by_customer.setdefault(i, []).append(variable)
    for variables in by_customer.values():
        if len(variables) > 1:
            solver.Add(solver.Sum(variables) <= 1)
    solver.Add(solver.Sum([float(e.cost[k]) * v for k, v in x.items()]) <= budget)
    if max_contacts is not None:
        solver.Add(solver.Sum(list(x.values())) <= max_contacts)
    solver.Maximize(solver.Sum([float(profit[k]) * v for k, v in x.items()]))
    status = solver.Solve(parameters)
    if status != pywraplp.Solver.OPTIMAL:
        raise RuntimeError("the exact solver did not finish in time")
    level = np.zeros(len(profit), dtype=np.int64)
    for (i, j), variable in x.items():
        if variable.solution_value() > 0.5:
            level[i] = j + 1
    chosen = np.flatnonzero(level)
    columns = level[chosen] - 1
    return Solution(
        level,
        float("nan"),
        float(e.cost[chosen, columns].sum()),
        float(profit[chosen, columns].sum()),
    )
