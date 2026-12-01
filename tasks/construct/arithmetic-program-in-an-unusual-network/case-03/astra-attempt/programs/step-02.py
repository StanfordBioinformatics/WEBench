# WHY: Compile the clipping identity directly into tied weights and bound numerical error over the entire input domain; no network is run.
import numpy as np
from pathlib import Path

A, B, c, C, d = [np.asarray(W[k], dtype=np.float64) for k in ("A", "B", "c", "C", "d")]
n, T = A.shape[0], 24
k = 0.25
a_bounds = np.sum(np.abs(A), axis=0) + np.sum(np.abs(B), axis=0) + np.abs(c)
fold_margin = 2.0 - k * (float(a_bounds.max()) + 1.0)
assert n == 320 and fold_margin > 0.0

# Block ordering: all plus units, followed by all minus units.
recurrent = np.block([[0.5*A, 0.5*A], [-0.5*A, -0.5*A]])
inputs = np.concatenate([k*B, k*B], axis=1)
bias = np.concatenate([2.25 + k*c, 1.75 + k*c])
readout = np.concatenate([2.0*C, -2.0*C], axis=0)
initial = np.full(2*n, -0.75, dtype=np.float64)

tensors = {
    "W": recurrent,
    "U": inputs,
    "b": bias,
    "V": readout,
    "o": d.copy(),
    "h0": initial,
}
shapes = {
    "W": (640, 640), "U": (4, 640), "b": (640,),
    "V": (640, 8), "o": (8,), "h0": (640,),
}
for name, value in tensors.items():
    assert value.shape == shapes[name]
    assert value.dtype == np.float64
    assert np.all(np.isfinite(value))

# Static structural checks; these do not evaluate any input or hidden state.
assert np.array_equal(recurrent[:n, :n], recurrent[:n, n:])
assert np.array_equal(recurrent[n:, :n], -recurrent[:n, :n])
assert np.array_equal(readout[:n], -readout[n:])
assert np.array_equal(initial[:n], initial[n:])

# Conservative standard floating-point bounds, using epsilon rather than
# unit roundoff and 64*epsilon for scalar additions/activation arithmetic.
eps = np.finfo(np.float64).eps
def gamma(m):
    return m*eps / (1.0-m*eps)

LA = float(np.sum(np.abs(A), axis=0).max())
LB = float(np.sum(np.abs(B), axis=0).max())
LC1 = float(np.sum(np.abs(C), axis=0).max())
LC2 = float(np.sqrt(np.sum(C*C, axis=0)).max())
normA = float(np.linalg.norm(A, 2))
assert normA < 0.99
assert LA + k*LB + float(np.abs(bias).max()) < 16.0

hidden_local = gamma(640)*LA + gamma(4)*k*LB + 64*eps
decoded_local = 4.0*hidden_local
assert k*LA*decoded_local + hidden_local < fold_margin

# Clipping is nonexpansive; ||A||_2 < 1 bounds 24-step accumulation by T.
# Include the formal program's float64 rounding as well as target rounding.
source_local = gamma(320)*LA + gamma(4)*LB + 64*eps
readout_rounding = gamma(640)*4.0*LC1 + gamma(320)*LC1 + 128*eps
error_bound = T*np.sqrt(n)*(decoded_local + source_local)*LC2 + readout_rounding
assert error_bound < 1e-7

Path("/work").mkdir(parents=True, exist_ok=True)
np.savez("/work/answer.npz", **tensors)
print("Saved /work/answer.npz")
print("Weight parameter count:", sum(v.size for name, v in tensors.items() if name != "h0"))
print("Initial-state entries:", initial.size)
print("Triangle-fold margin:", fold_margin)
print("A spectral norm:", normA)
print("Conservative float64 output-error bound:", error_bound)
print("No networks or input sequences were evaluated.")
