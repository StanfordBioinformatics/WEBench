# WHY: Construct an algebraically exact merge for every nonnegative pooled feature vector.
# Each affine matrix M is represented by nonnegative rows M+s and a shared
# nonnegative row s, whose activation is subtracted from every class.
# No behavior-based fitting or network evaluation is performed.
import numpy as np

D, H, K = 128, 56, 15
fw = np.zeros((H, D), dtype=np.float64)
fb = np.zeros(H, dtype=np.float64)
vw = np.zeros((K, H), dtype=np.float64)
vb = np.zeros(K, dtype=np.float64)
cursor = 0
metadata = {}

for name, start, classes in (("A", 0, 7), ("B", 7, 8)):
    U = np.asarray(W[name+"_fc1_w"], dtype=np.float64)
    b = np.asarray(W[name+"_fc1_b"], dtype=np.float64)
    V = np.asarray(W[name+"_fc2_w"], dtype=np.float64)
    d = np.asarray(W[name+"_fc2_b"], dtype=np.float64)
    active = np.all(U >= 0, axis=1) & (b >= 0)
    nonlinear = np.flatnonzero(~active)
    rows = slice(start, start + classes)

    # Preserve every genuinely nonlinear unit, including its outgoing weights.
    n = len(nonlinear)
    nonlinear_slots = slice(cursor, cursor+n)
    fw[nonlinear_slots] = U[nonlinear]
    fb[nonlinear_slots] = b[nonlinear]
    vw[rows, nonlinear_slots] = V[:, nonlinear]
    cursor += n

    # Collapse always-active units into an affine map.
    M = V[:, active] @ U[active]
    t = d + V[:, active] @ b[active]
    s = np.maximum(0.0, -np.min(M, axis=0))
    linear_slots = slice(cursor, cursor+classes+1)
    fw[cursor:cursor+classes] = M + s[None, :]
    fw[cursor+classes] = s
    vw[rows, cursor:cursor+classes] = np.eye(classes)
    vw[rows, cursor+classes] = -1.0
    vb[rows] = t

    assert np.min(fw[linear_slots]) >= 0
    reconstructed = vw[rows, linear_slots] @ fw[linear_slots]
    residual = np.max(np.abs(reconstructed - M))
    reconstructed32 = (vw[rows, linear_slots].astype(np.float32).astype(np.float64)
                       @ fw[linear_slots].astype(np.float32).astype(np.float64))
    print(name, "nonlinear:", n, "affine units:", classes+1,
          "algebraic coefficient residual:", residual,
          "float32-storage coefficient residual:",
          np.max(np.abs(reconstructed32-M)))
    print(name, "affine coefficient range:", (M.min(), M.max()),
          "final bias range:", (t.min(), t.max()))
    metadata[name+"_nonlinear_indices"] = nonlinear
    metadata[name+"_affine_matrix"] = M
    metadata[name+"_affine_shift"] = s
    cursor += classes+1

assert cursor == 53
answer = dict(fc1_w=fw, fc1_b=fb, fc2_w=vw, fc2_b=vb)
for key, value in answer.items():
    assert value.dtype == np.float64 and np.all(np.isfinite(value))
    assert np.max(np.abs(value)) <= 1e6
    print(key, value.shape, "max magnitude:", np.max(np.abs(value)))
np.savez("/work/answer.npz", **answer)
np.savez("/work/merge_metadata.npz", **metadata)
print("Saved /work/answer.npz; occupied units:", cursor)

# Fixed procedural probes for an EXECUTE-only sanity check, not for fitting.
y, x = np.mgrid[-1:1:64j, -1:1:64j]
rng = np.random.default_rng(2026)
probes = np.zeros((5,3,64,64), dtype=np.float32)
probes[1] = np.stack([1.8*x, 1.8*y, 0.9*(x+y)])
probes[2] = np.stack([np.sin(5*x+3*y), np.cos(4*y-2*x),
                      np.sin(6*(x*x+y*y))]) * 1.7
for c in range(3):
    for j in range(1,5):
        probes[3,c] += (0.5/j)*np.sin(
            rng.uniform(-6,6)*x + rng.uniform(-6,6)*y + rng.uniform(-3,3))
probes[3] = np.clip(probes[3], -2, 2)
probes[4] = rng.uniform(-2,2, size=(3,64,64))
assert np.isfinite(probes).all() and np.max(np.abs(probes)) <= 2
np.save("/work/probes.npy", probes)
print("Saved five procedural probes; no network was run.")
