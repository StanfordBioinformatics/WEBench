# WHY: Inspect weight arrays in W, verify shapes/dtypes/dyadic structure, and inspect layer 1 exact interval bounds and unit alignment.
import numpy as np
from fractions import Fraction

print("Keys in W:", sorted(W.keys()))
for k in sorted(W.keys()):
    arr = W[k]
    print(f"  {k}: shape={arr.shape}, dtype={arr.dtype}, min={arr.min():.6g}, max={arr.max():.6g}, nnz={np.count_nonzero(arr)}")

# Check available solvers/packages
for mod in ["scipy", "sympy", "networkx", "z3", "pulp", "cvxpy", "ortools", "highspy"]:
    try:
        __import__(mod)
        print(f"Module available: {mod}")
    except ImportError:
        pass

# Check dyadic exponent range of weights
def check_dyadic(arr):
    nz = arr[arr != 0]
    if nz.size == 0:
        return (0, 0)
    mant, exp = np.frexp(nz)
    # exact binary fraction: check smallest power of 2
    min_p = 100
    max_p = -100
    for val in nz[:500]:
        f = Fraction(float(val))
        d = f.denominator
        # d is a power of 2
        p = d.bit_length() - 1
        assert (1 << p) == d, f"Non-dyadic: {val} -> {f}"
        min_p = min(min_p, -p)
        max_p = max(max_p, f.numerator.bit_length() - p)
    return (min_p, max_p)

for k in sorted(W.keys()):
    print(f"  {k} dyadic bit-range sample: {check_dyadic(W[k])}")

# Quick float64 preview of Layer 1 interval bounds (exact check to follow)
for net in ["A", "B"]:
    W1 = W[f"{net}_W1"]
    b1 = W[f"{net}_b1"]
    rad = np.sum(np.abs(W1), axis=1)
    lo = b1 - rad
    hi = b1 + rad
    n_dead = np.sum(hi <= 0)
    n_lin = np.sum(lo >= 0)
    n_split = np.sum((lo < 0) & (hi > 0))
    min_abs_hi = np.min(np.abs(hi))
    min_abs_lo = np.min(np.abs(lo))
    print(f"Layer 1 {net}: dead(hi<=0)={n_dead}, linear(lo>=0)={n_lin}, split={n_split}, min|hi|={min_abs_hi:.3e}, min|lo|={min_abs_lo:.3e}")
