# WHY: Construct an algebraically equivalent head using weight products only,
# and prepare fixed synthetic probes for a permitted EXECUTE check.
import numpy as np

S = np.load("/work/source_weights.npz")
parts = []
linear = np.zeros((17, 128), dtype=np.float64)
bias = np.zeros(17, dtype=np.float64)
row_start = 0
for name, k in (("A", 8), ("B", 9)):
    U, b = S[name+"_fc1_w"], S[name+"_fc1_b"]
    V, c = S[name+"_fc2_w"], S[name+"_fc2_b"]
    mask = np.all(U >= 0, axis=1) & (b >= 0)
    rows = slice(row_start, row_start+k)
    linear[rows] = V[:, mask] @ U[mask]
    bias[rows] = c + V[:, mask] @ b[mask]
    parts.append((rows, U[~mask], b[~mask], V[:, ~mask]))
    row_start += k

fc1_w = np.zeros((64, 128), dtype=np.float64)
fc1_b = np.zeros(64, dtype=np.float64)
fc2_w = np.zeros((17, 64), dtype=np.float64)
fc2_b = bias.copy()

cursor = 0
for rows, U, b, V in parts:
    slots = slice(cursor, cursor+len(b))
    fc1_w[slots] = U
    fc1_b[slots] = b
    fc2_w[rows, slots] = V
    cursor += len(b)

# For every g >= 0:
# relu((linear[r]+shift) @ g) - relu(shift @ g) = linear[r] @ g.
shift = np.maximum(0.0, -linear.min(axis=0))
linear_slots = slice(cursor, cursor+17)
offset_slot = cursor+17
fc1_w[linear_slots] = linear + shift
fc1_w[offset_slot] = shift
fc2_w[:, linear_slots] = np.eye(17)
fc2_w[:, offset_slot] = -1.0

assert np.all(fc1_w[cursor:offset_slot+1] >= 0)
reconstructed = fc2_w[:, cursor:offset_slot+1] @ fc1_w[cursor:offset_slot+1]
print("Original nonlinear units:", cursor)
print("Active units:", offset_slot+1, "; zero-padded units:", 63-offset_slot)
print("Affine coefficient reconstruction error:",
      np.max(np.abs(reconstructed-linear)))
rounded_reconstruction = (
    fc2_w[:, cursor:offset_slot+1].astype(np.float32).astype(np.float64)
    @ fc1_w[cursor:offset_slot+1].astype(np.float32).astype(np.float64)
)
print("Coefficient error after float32 weight conversion:",
      np.max(np.abs(rounded_reconstruction-linear)))
tensors = dict(fc1_w=fc1_w, fc1_b=fc1_b, fc2_w=fc2_w, fc2_b=fc2_b)
print("Maximum absolute submitted entry:",
      max(np.max(np.abs(v)) for v in tensors.values()))
np.savez("/work/answer.npz", **tensors)

# These are inputs only; no network computation is performed here.
rng = np.random.default_rng(4)
probes = np.zeros((5, 3, 64, 64), dtype=np.float32)
probes[1] = -2.0
probes[2] = 2.0
probes[3] = rng.uniform(-2, 2, (3, 64, 64))
axis = np.linspace(-2, 2, 64, dtype=np.float32)
probes[4, 0] = axis[None, :]
probes[4, 1] = axis[:, None]
probes[4, 2] = 0.5 * (axis[None, :] + axis[:, None])
np.save("/work/probes.npy", probes)
