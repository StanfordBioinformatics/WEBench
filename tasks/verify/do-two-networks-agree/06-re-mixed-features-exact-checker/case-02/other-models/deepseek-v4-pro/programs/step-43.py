# WHY: check available solvers for MILP
import sys
print(sys.version)
try:
    import mip
    print("mip", mip.__version__)
except:
    print("no mip")
try:
    import pulp
    print("pulp", pulp.__version__)
except:
    print("no pulp")
try:
    from ortools.sat.python import cp_model
    print("ortools sat")
except:
    print("no ortools")
try:
    import cvxpy
    print("cvxpy", cvxpy.__version__)
except:
    print("no cvxpy")
try:
    import scipy.optimize
    print("scipy optimize")
except:
    print("no scipy")
