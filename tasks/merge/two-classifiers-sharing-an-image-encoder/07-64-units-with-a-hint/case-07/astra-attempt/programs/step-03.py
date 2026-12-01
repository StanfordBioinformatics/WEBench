# WHY: Construct an algebraically equivalent 54-unit head, padded to 64,
# using only source weights; create artificial inputs for an EXECUTE-only sanity check.
import numpy as np
import json

F = np.zeros((64,128), dtype=np.float64)
b = np.zeros(64, dtype=np.float64)
G = np.zeros((13,64), dtype=np.float64)
d = np.zeros(13, dtype=np.float64)
cursor = 0
offset = 0
report = []

for name, K in [("A",6), ("B",7)]:
    U = W[name+"_fc1_w"]
    ub = W[name+"_fc1_b"]
    V = W[name+"_fc2_w"]
    vb = W[name+"_fc2_b"]
    linear = np.all(U >= 0, axis=1) & (ub >= 0)
    other = np.flatnonzero(~linear)
    n = len(other)
    rows = slice(offset, offset+K)

    # Retain every potentially nonlinear unit and its outgoing weights.
    F[cursor:cursor+n] = U[other]
    b[cursor:cursor+n] = ub[other]
    G[rows, cursor:cursor+n] = V[:,other]
    cursor += n

    # Linear units contribute M g + c because g is nonnegative.
    M = V[:,linear] @ U[linear]
    c = vb + V[:,linear] @ ub[linear]
    s = np.maximum(0.0, -M.min(axis=0))
    P = M + s[None,:]
    assert np.all(P >= 0) and np.all(s >= 0)

    # relu(P g) - relu(s g) = M g throughout the nonnegative orthant.
    F[cursor:cursor+K] = P
    G[rows, cursor:cursor+K] = np.eye(K)
    F[cursor+K] = s
    G[rows, cursor+K] = -1.0
    d[rows] = c

    reconstruction = P - s[None,:]
    rounded_reconstruction = (
        P.astype(np.float32).astype(np.float64)
        - s.astype(np.float32).astype(np.float64)[None,:]
    )
    report.append({
        "head": name,
        "linear_units": int(linear.sum()),
        "retained_nonlinear_units": n,
        "linear_map_reconstruction_max_error": float(np.max(np.abs(reconstruction-M))),
        "float32_parameter_map_max_error": float(np.max(np.abs(rounded_reconstruction-M))),
        "max_shift_coefficient": float(s.max()),
    })
    cursor += K+1
    offset += K

arrays = dict(fc1_w=F, fc1_b=b, fc2_w=G, fc2_b=d)
assert cursor == 54
for a in arrays.values():
    assert a.dtype == np.float64 and np.isfinite(a).all()
    assert np.max(np.abs(a)) <= 1e6
np.savez("/work/answer.npz", **arrays)
print(json.dumps(report, indent=2))
print("Used units:", cursor, "; zero padding:", 64-cursor)
print("Maximum submitted magnitude:", max(np.max(np.abs(a)) for a in arrays.values()))

# These inputs are not used to choose or fit any weights.
rng = np.random.default_rng(6)
images = np.zeros((5,3,64,64), dtype=np.float32)
images[1] = -2.0
images[2] = 2.0
images[3] = np.linspace(-2.0,2.0,64,dtype=np.float32)[None,None,:]
images[4] = rng.uniform(-2.0,2.0,size=(3,64,64)).astype(np.float32)
np.save("/work/sanity_inputs.npy", images)
