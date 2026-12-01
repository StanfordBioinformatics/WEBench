# WHY: Construct an algebraically equivalent 53-unit head from weight products and nonnegativity; pad to 64 units. Also prepare synthetic inputs solely for an EXECUTE sanity check, not fitting.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)

fc1_w = np.zeros((64, 128), dtype=np.float64)
fc1_b = np.zeros(64, dtype=np.float64)
fc2_w = np.zeros((15, 64), dtype=np.float64)
fc2_b = np.zeros(15, dtype=np.float64)

cursor = 0
offset = 0
for name in ("A", "B"):
    U = np.asarray(W[name+"_fc1_w"], dtype=np.float64)
    b = np.asarray(W[name+"_fc1_b"], dtype=np.float64)
    V = np.asarray(W[name+"_fc2_w"], dtype=np.float64)
    d = np.asarray(W[name+"_fc2_b"], dtype=np.float64)
    k = V.shape[0]
    active = np.all(U >= 0, axis=1) & (b >= 0)
    nonlinear = ~active
    n = int(nonlinear.sum())
    rows = slice(offset, offset+k)

    # Preserve every remaining ReLU, with its original incoming and outgoing weights.
    fc1_w[cursor:cursor+n] = U[nonlinear]
    fc1_b[cursor:cursor+n] = b[nonlinear]
    fc2_w[rows, cursor:cursor+n] = V[:, nonlinear]
    cursor += n

    # Collapse the always-active source units to an affine map Lg+c.
    L = V[:, active] @ U[active]
    c = d + V[:, active] @ b[active]
    shift = np.maximum(0.0, -np.min(L, axis=0))
    shifted = L + shift[None, :]
    assert np.all(shifted >= 0) and np.all(shift >= 0)

    # For g>=0: relu((L_i+shift)g)-relu(shift*g) = L_i*g.
    start = cursor
    fc1_w[start:start+k] = shifted
    fc2_w[rows, start:start+k] = np.eye(k)
    fc1_w[start+k] = shift
    fc2_w[rows, start+k] = -1.0
    fc2_b[rows] = c
    cursor += k+1

    reconstructed = shifted - shift[None, :]
    rounded_reconstruction = shifted.astype(np.float32).astype(np.float64) - shift.astype(np.float32).astype(np.float64)[None, :]
    print(name, "retained nonlinear units:", n, "affine units:", k+1,
          "algebraic coefficient residual:", np.max(np.abs(reconstructed-L)),
          "float32 coefficient residual:", np.max(np.abs(rounded_reconstruction-L)))
    offset += k

assert cursor == 53 and offset == 15
arrays = dict(fc1_w=fc1_w, fc1_b=fc1_b, fc2_w=fc2_w, fc2_b=fc2_b)
for key, value in arrays.items():
    assert value.dtype == np.float64 and np.isfinite(value).all()
    assert np.max(np.abs(value)) <= 1e6
    print(key, value.shape, "max magnitude", np.max(np.abs(value)))
np.savez("/work/answer.npz", **arrays)
print("Constructed units:", cursor, "; zero padding units:", 64-cursor)

images = np.zeros((4, 3, 64, 64), dtype=np.float32)
images[0] = -2.0
# images[1] remains uniform mid-gray.
ramp = np.linspace(-2, 2, 64, dtype=np.float32)
images[2, 0] = ramp[None, :]
images[2, 1] = ramp[:, None]
images[2, 2] = (ramp[:, None] + ramp[None, :]) / 2
images[3] = np.random.default_rng(807).uniform(-2, 2, (3, 64, 64)).astype(np.float32)
np.save("/work/sanity_inputs.npy", images)
print("Saved candidate and four synthetic sanity-check images.")
