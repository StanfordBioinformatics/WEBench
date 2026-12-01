# WHY: Check available MILP/LP solvers.
import sys
try:
    import pulp
    print("pulp available, version:", pulp.__version__)
except ImportError:
    print("pulp not available")

try:
    import ortools
    print("ortools available")
except ImportError:
    print("ortools not available")

try:
    import mip
    print("mip available, version:", mip.__version__)
except ImportError:
    print("mip not available")

try:
    import cylp
    print("cylp available")
except ImportError:
    print("cylp not available")

try:
    import cvxopt
    print("cvxopt available")
except ImportError:
    print("cvxopt not available")

try:
    from scipy.optimize import linprog
    print("scipy linprog available")
except ImportError:
    print("scipy linprog not available")
