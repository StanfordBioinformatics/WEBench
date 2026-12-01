# WHY: Check which LP/MILP solver interfaces exist in the sandbox (scipy version/milp, highspy, pulp, ortools, cvxpy) so the bound-tightening + MILP analysis can be implemented efficiently. No network involved.
import importlib, sys, time
import numpy as np, scipy
print("python", sys.version.split()[0], "numpy", np.__version__, "scipy", scipy.__version__)
for m in ["highspy", "pulp", "ortools", "cvxpy", "mip", "gurobipy", "pyscipopt", "cylp", "pyomo", "z3", "docplex", "swiglpk", "scipy.optimize._highspy", "scipy.optimize._highs"]:
    try:
        mod = importlib.import_module(m)
        print("OK  ", m, getattr(mod, "__version__", ""))
    except Exception as e:
        print("no  ", m, type(e).__name__)
from scipy.optimize import milp, LinearConstraint, Bounds, linprog
import scipy.sparse as sp
# tiny timing test of linprog overhead with a 200-var dense LP
rng = np.random.default_rng(0)
A = rng.standard_normal((600, 200)); b = np.abs(rng.standard_normal(600)) + 1
t0 = time.time()
for _ in range(20):
    c = rng.standard_normal(200)
    r = linprog(c, A_ub=A, b_ub=b, bounds=[(-1, 1)] * 200, method="highs")
print("20 dense LPs 600x200: %.2fs" % (time.time() - t0))
import os
print("cpu count", os.cpu_count())
