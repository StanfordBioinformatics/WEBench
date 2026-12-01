# WHY: Build an algebraically equivalent merged head using weight products only.
# Nonnegative pooled features make the identified source units exactly linear.
import numpy as np
import os

os.makedirs("/work", exist_ok=True)
fc1_w = np.zeros((64, 128), dtype=np.float64)
fc1_b = np.zeros(64, dtype=np.float64)
fc2_w = np.zeros((16, 64), dtype=np.float64)
fc2_b = np.zeros(16, dtype=np.float64)
L = np.zeros((16, 128), dtype=np.float64)
cursor = 0

for name, offset in (("A", 0), ("B", 8)):
    U = np.asarray(W[name+"_fc1_w"])
    b = np.asarray(W[name+"_fc1_b"])
    V = np.asarray(W[name+"_fc2_w"])
    c = np.asarray(W[name+"_fc2_b"])
    linear = (U.min(axis=1) >= 0) & (b >= 0)
    nonlinear = np.flatnonzero(~linear)
    n = len(nonlinear)
    fc1_w[cursor:cursor+n] = U[nonlinear]
    fc1_b[cursor:cursor+n] = b[nonlinear]
    fc2_w[offset:offset+8, cursor:cursor+n] = V[:, nonlinear]
    L[offset:offset+8] = V[:, linear] @ U[linear]
    fc2_b[offset:offset+8] = c + V[:, linear] @ b[linear]
    cursor += n

assert cursor == 35

# For every g >= 0, relu((L_i+s)g) - relu(sg) = L_i g.
s = np.maximum(0.0, -L.min(axis=0))
fc1_w[cursor:cursor+16] = L + s[None, :]
fc1_w[cursor+16] = s
fc2_w[:, cursor:cursor+16] = np.eye(16)
fc2_w[:, cursor+16] = -1.0
used = cursor + 17
assert used <= 64
assert np.all(fc1_w[cursor:used] >= 0)

answer = dict(fc1_w=fc1_w, fc1_b=fc1_b, fc2_w=fc2_w, fc2_b=fc2_b)
for a in answer.values():
    assert a.dtype == np.float64
    assert np.isfinite(a).all() and np.abs(a).max() <= 1e6
np.savez("/work/answer.npz", **answer)

# These are coefficient identities, not evaluations on input features.
linear_residual = fc2_w[:, cursor:used] @ fc1_w[cursor:used] - L
rounded_U = fc1_w.astype(np.float32).astype(np.float64)
rounded_V = fc2_w.astype(np.float32).astype(np.float64)
rounded_residual = rounded_V[:, cursor:used] @ rounded_U[cursor:used] - L
print("Construction: algebraic_merge")
print("Nonlinear units:", cursor, "linear units:", 17, "unused:", 64-used)
print("Maximum coefficient identity residual:", np.abs(linear_residual).max())
print("Maximum coefficient residual after float32 storage:", np.abs(rounded_residual).max())
print("Maximum tensor magnitudes:", {k: float(np.abs(v).max()) for k,v in answer.items()})

# Fixed synthetic probes for an EXECUTE-only numerical sanity check.
# No source network or candidate is evaluated here.
probes = np.zeros((5, 3, 64, 64), dtype=np.float64)
probes[1] = -2.0
probes[2] = 2.0
ramp = np.linspace(-2.0, 2.0, 64)
probes[3, 0] = ramp[None, :]
probes[3, 1] = ramp[:, None]
probes[3, 2] = (ramp[None, :] + ramp[:, None]) / 2.0
rng = np.random.default_rng(5317)
probes[4] = rng.uniform(-2.0, 2.0, (3, 64, 64))
np.save("/work/probes.npy", probes)
