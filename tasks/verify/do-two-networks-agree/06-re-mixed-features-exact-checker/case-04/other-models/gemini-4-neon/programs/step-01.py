# WHY: Inspect the structure, norms, dyadic precision, and layer-1 box interval bounds of weights W for networks A and B, and check available solvers.
import numpy as np
from fractions import Fraction
import scipy, sympy, networkx

print("Keys in W:", sorted(W.keys()))
for k in sorted(W.keys()):
    arr = W[k]
    nz = np.count_nonzero(arr)
    absmax = np.max(np.abs(arr)) if arr.size else 0
    # Check max binary exponent denominator
    vals = arr.ravel()
    nz_vals = vals[vals != 0]
    min_abs = np.min(np.abs(nz_vals)) if nz_vals.size else 0
    # exact dyadic check on a sample or all
    max_denom_pow = 0
    for v in nz_vals[:2000]:
        f = Fraction(float(v))
        d = f.denominator
        assert (d & (d - 1)) == 0, f"Non-dyadic in {k}: {v}"
        max_denom_pow = max(max_denom_pow, d.bit_length() - 1)
    print(f"  {k:5s}: shape={str(arr.shape):10s} dtype={arr.dtype} nnz={nz:6d}/{arr.size:6d} min|nz|={min_abs:.3e} max|v|={absmax:.3e} max_denom=2^{max_denom_pow}")

# Check available MILP/LP/SMT packages
for mod in ["scipy.optimize", "pulp", "cvxpy", "ortools", "z3", "highspy", "mip"]:
    try:
        __import__(mod)
        print(f"Module available: {mod}")
    except Exception:
        pass

# Layer 1 exact interval bounds over [-1, 1]^16
for name in ["A", "B"]:
    W1, b1 = W[f"{name}_W1"], W[f"{name}_b1"]
    rad = np.sum(np.abs(W1), axis=1)
    lo = b1 - rad
    hi = b1 + rad
    dead = np.sum(hi <= 0)
    lin = np.sum(lo >= 0)
    amb = np.sum((lo < 0) & (hi > 0))
    zero_rows = np.sum((rad == 0) & (b1 == 0))
    print(f"Net {name} L1 (float64 interval bounds): dead(hi<=0)={dead}, linear(lo>=0)={lin}, active/amb={amb}, exact_zero={zero_rows}")
    print(f"  lo quantiles: {np.quantile(lo, [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1])}")
    print(f"  hi quantiles: {np.quantile(hi, [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1])}")
