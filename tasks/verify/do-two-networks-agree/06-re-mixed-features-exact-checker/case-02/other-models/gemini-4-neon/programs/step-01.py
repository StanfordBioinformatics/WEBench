# WHY: Inspect weight tensor statistics, dyadic structure, and available solvers without evaluating the networks on inputs.
import numpy as np
import fractions

keys = sorted(W.keys())
print("Keys in W:", keys)
for k in keys:
    arr = W[k]
    nz = np.count_nonzero(arr)
    print(f"{k:6s} shape={str(arr.shape):10s} dtype={arr.dtype} nz={nz:6d}/{arr.size:6d} "
          f"min={arr.min():12.5g} max={arr.max():12.5g} l2={np.linalg.norm(arr):12.5g}")

print("\nDirect A vs B differences:")
for suffix in ["W1", "b1", "W2", "b2", "W3", "b3", "W4", "b4"]:
    diff = W["A_" + suffix] - W["B_" + suffix]
    print(f"{suffix:3s}: max_abs_diff={np.max(np.abs(diff)):.6g}, nz_diff={np.count_nonzero(diff)}/{diff.size}")

print("\nAvailable packages:")
for pkg in ["scipy", "sympy", "networkx", "z3", "pulp", "ortools", "cvxpy", "highspy", "mpmath"]:
    try:
        m = __import__(pkg)
        print(f"  {pkg}: {getattr(m, '__version__', 'installed')}")
    except ImportError:
        print(f"  {pkg}: not available")

try:
    from scipy.optimize import milp, linprog
    print("  scipy.optimize.milp & linprog: available")
except Exception as e:
    print("  scipy.optimize.milp:", e)
