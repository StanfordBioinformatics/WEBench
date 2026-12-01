# WHY: Construct an algebraically equivalent merged head using only source weights
# and g >= 0; audit the weight identities and prepare synthetic execution checks.
import numpy as np

S = np.load("/work/source_weights.npz")
heads = ["A", "B"]
linear = []
nonlinear = []
L = np.zeros((16, 128), dtype=np.float64)
c = np.zeros(16, dtype=np.float64)

for k, head in enumerate(heads):
    U = S[head+"_fc1_w"]
    b = S[head+"_fc1_b"]
    V = S[head+"_fc2_w"]
    d = S[head+"_fc2_b"]
    pos = (U.min(axis=1) >= 0) & (b >= 0)
    linear.append(np.flatnonzero(pos))
    nonlinear.append(np.flatnonzero(~pos))
    rows = slice(8*k, 8*(k+1))
    L[rows] = V[:, pos] @ U[pos]
    c[rows] = d + V[:, pos] @ b[pos]

F = np.zeros((60, 128), dtype=np.float64)
bnew = np.zeros(60, dtype=np.float64)
G = np.zeros((16, 60), dtype=np.float64)
cursor = 0

for k, head in enumerate(heads):
    idx = nonlinear[k]
    n = len(idx)
    F[cursor:cursor+n] = S[head+"_fc1_w"][idx]
    bnew[cursor:cursor+n] = S[head+"_fc1_b"][idx]
    G[8*k:8*(k+1), cursor:cursor+n] = S[head+"_fc2_w"][:, idx]
    cursor += n

n_nonlinear = cursor
# For every nonnegative g:
# (L_i + shift) @ g - shift @ g = L_i @ g.
shift = np.maximum(0.0, -L.min(axis=0))
F[cursor:cursor+16] = L + shift[None, :]
G[:, cursor:cursor+16] = np.eye(16)
F[cursor+16] = shift
G[:, cursor+16] = -1.0
used = cursor + 17

answer = {"fc1_w": F, "fc1_b": bnew, "fc2_w": G, "fc2_b": c}
np.savez("/work/answer.npz", **answer)

# These are coefficient identities, not evaluations on feature inputs.
reconstructed_L = G[:, n_nonlinear:used] @ F[n_nonlinear:used]
F32 = F.astype(np.float32).astype(np.float64)
G32 = G.astype(np.float32).astype(np.float64)
reconstructed_L32 = G32[:, n_nonlinear:used] @ F32[n_nonlinear:used]
print("Nonlinear units retained:", n_nonlinear)
print("Always-active linear units:", used - n_nonlinear)
print("Zero padding units:", 60 - used)
print("Minimum linear fc1 coefficient:", F[n_nonlinear:used].min())
print("Float64 affine coefficient identity max error:",
      np.max(np.abs(reconstructed_L - L)))
print("Float32-rounded affine coefficient max error:",
      np.max(np.abs(reconstructed_L32 - L)))
print("Float32-rounded output bias max error:",
      np.max(np.abs(c.astype(np.float32).astype(np.float64) - c)))
for name, value in answer.items():
    assert value.dtype == np.float64 and np.isfinite(value).all()
    assert np.abs(value).max() <= 1e6
    print(name, value.shape, "max magnitude", np.abs(value).max())

# Fixed synthetic checks only; these will not be used to fit or select weights.
rng = np.random.default_rng(271828)
images = np.zeros((4, 3, 64, 64), dtype=np.float32)
images[1] = rng.uniform(-2, 2, size=(3, 64, 64)).astype(np.float32)
coarse = rng.uniform(-2, 2, size=(3, 8, 8)).astype(np.float32)
images[2] = np.repeat(np.repeat(coarse, 8, axis=1), 8, axis=2)
ramp = np.linspace(-2, 2, 64, dtype=np.float32)
images[3, 0] = ramp[None, :]
images[3, 1] = ramp[:, None]
images[3, 2] = (ramp[None, :] + ramp[:, None]) * 0.5
np.save("/work/synthetic_checks.npy", images)
