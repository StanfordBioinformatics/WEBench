# WHY: Construct an algebraic merge and verify parameter identities, without evaluating any network on inputs.
import numpy as np

src = np.load("/work/source_weights.npz")
fw = np.zeros((56, 128), dtype=np.float64)
fb = np.zeros(56, dtype=np.float64)
vw = np.zeros((17, 56), dtype=np.float64)
vb = np.zeros(17, dtype=np.float64)
cursor = 0
records = []

for name, start, k in (("A", 0, 8), ("B", 8, 9)):
    U = src[name+"_fc1_w"]
    b = src[name+"_fc1_b"]
    V = src[name+"_fc2_w"]
    d = src[name+"_fc2_b"]
    affine = np.all(U >= 0, axis=1) & (b >= 0)
    nonlinear = ~affine
    m = int(nonlinear.sum())
    rows = slice(start, start+k)

    # Keep every nonlinear ReLU path unchanged.
    kept = slice(cursor, cursor+m)
    fw[kept] = U[nonlinear]
    fb[kept] = b[nonlinear]
    vw[rows, kept] = V[:, nonlinear]
    cursor += m

    # Collapse always-active units to one affine map.
    L = V[:, affine] @ U[affine]
    e = V[:, affine] @ b[affine] + d

    # Nonnegative shifted rows and a nonnegative carrier are always active
    # on g >= 0. Subtracting the carrier recovers L g + e.
    carrier_w = np.maximum(0.0, -np.min(L, axis=0))
    carrier_b = max(0.0, -float(np.min(e)))
    linear = slice(cursor, cursor+k)
    carrier = cursor+k
    fw[linear] = L + carrier_w
    fb[linear] = e + carrier_b
    fw[carrier] = carrier_w
    fb[carrier] = carrier_b
    vw[rows, linear] = np.eye(k)
    vw[rows, carrier] = -1.0
    assert np.all(fw[linear] >= 0) and np.all(fb[linear] >= 0)
    cursor += k+1
    records.append((name, rows, kept, linear, carrier, L, e, nonlinear))

assert cursor == 54
# Store the exact float32 parameter values in the required float64 arrays.
arrays = {
    "fc1_w": fw.astype(np.float32).astype(np.float64),
    "fc1_b": fb.astype(np.float32).astype(np.float64),
    "fc2_w": vw.astype(np.float32).astype(np.float64),
    "fc2_b": vb.astype(np.float32).astype(np.float64),
}
for key, arr in arrays.items():
    assert arr.dtype == np.float64
    assert np.all(np.isfinite(arr)) and np.max(np.abs(arr)) <= 1e6
    print(key, arr.shape, "max magnitude", float(np.max(np.abs(arr))))

for name, rows, kept, linear, carrier, L, e, nonlinear in records:
    U = src[name+"_fc1_w"]
    b = src[name+"_fc1_b"]
    V = src[name+"_fc2_w"]
    assert np.array_equal(arrays["fc1_w"][kept], U[nonlinear])
    assert np.array_equal(arrays["fc1_b"][kept], b[nonlinear])
    assert np.array_equal(arrays["fc2_w"][rows, kept], V[:, nonlinear])
    recovered_L = arrays["fc1_w"][linear] - arrays["fc1_w"][carrier]
    recovered_e = arrays["fc1_b"][linear] - arrays["fc1_b"][carrier]
    print(name, "nonlinear paths preserved:", int(nonlinear.sum()))
    print(name, "max affine coefficient rounding residual:",
          float(np.max(np.abs(recovered_L-L))))
    print(name, "max affine bias rounding residual:",
          float(np.max(np.abs(recovered_e-e))))

np.savez("/work/answer.npz", **arrays)
print("Saved /work/answer.npz; 54 used units, 2 zero units.")
