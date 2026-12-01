# WHY: Construct an algebraically equivalent, per-head centered classifier on g >= 0.
import numpy as np

Unew = np.zeros((52, 128), dtype=np.float64)
bnew = np.zeros(52, dtype=np.float64)
Vnew = np.zeros((18, 52), dtype=np.float64)
cnew = np.zeros(18, dtype=np.float64)
cursor = 0
cert = {}

for block, name in enumerate(("A", "B")):
    U = W[name+"_fc1_w"]
    b = W[name+"_fc1_b"]
    V = W[name+"_fc2_w"]
    c = W[name+"_fc2_b"]
    linear = np.all(U >= 0, axis=1) & (b >= 0)
    nonlinear = ~linear
    C = np.eye(9) - np.ones((9, 9))/9
    rows = slice(9*block, 9*(block+1))
    VC = C @ V

    # Retain every nonlinear ReLU exactly.
    n = int(nonlinear.sum())
    sl = slice(cursor, cursor+n)
    Unew[sl] = U[nonlinear]
    bnew[sl] = b[nonlinear]
    Vnew[rows, sl] = VC[:, nonlinear]
    cursor += n

    # Collapse all always-linear units into nine nonnegative affine rows.
    L = VC[:, linear] @ U[linear]
    shift = L.min(axis=0)
    M = L - shift[None, :]
    sl = slice(cursor, cursor+9)
    Unew[sl] = M
    Vnew[rows, sl] = C
    cnew[rows] = C @ (c + V[:, linear] @ b[linear])
    cursor += 9

    # Coefficient-only checks, not network evaluations.
    cert[name] = {
        "nonlinear_units": n,
        "linear_units_collapsed": int(linear.sum()),
        "minimum_new_linear_weight": float(M.min()),
        "affine_coefficient_residual": float(np.max(np.abs(C @ M - L))),
        "nonlinear_coefficient_residual": float(
            np.max(np.abs(Vnew[rows, cursor-9-n:cursor-9] - VC[:, nonlinear]))
        ),
    }

assert cursor == 52
arrays = dict(fc1_w=Unew, fc1_b=bnew, fc2_w=Vnew, fc2_b=cnew)
assert all(a.dtype == np.float64 and np.isfinite(a).all()
           and np.max(np.abs(a)) <= 1e6 for a in arrays.values())
np.savez("/work/answer.npz", **arrays)
print("Algebraic certificate:", cert)
print("Maximum absolute submitted entries:",
      {k: float(np.max(np.abs(v))) for k, v in arrays.items()})

# Prepare five independent arithmetic probes; no fitting will use their results.
rng = np.random.default_rng(817)
images = np.zeros((5, 3, 64, 64), dtype=np.float64)
images[1] = -2
images[2] = 2
images[3] = rng.uniform(-2, 2, (3, 64, 64))
yy, xx = np.mgrid[-1:1:64j, -1:1:64j]
images[4, 0] = 2*xx
images[4, 1] = 2*yy
images[4, 2] = 2*np.sin(8*xx)*np.cos(6*yy)
np.save("/work/arithmetic_probes.npy", images)
