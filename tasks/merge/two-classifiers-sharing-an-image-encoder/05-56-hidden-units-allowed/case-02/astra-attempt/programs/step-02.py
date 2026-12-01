# WHY: Construct an algebraically equivalent head using only weight products and nonnegative-domain identities.
import numpy as np
S = np.load("/work/source_weights.npz")
F1 = np.zeros((56,128), dtype=np.float64)
b1 = np.zeros(56, dtype=np.float64)
F2 = np.zeros((16,56), dtype=np.float64)
b2 = np.zeros(16, dtype=np.float64)
cursor = 0
details = []

for head, start in [("A",0), ("B",8)]:
    U = S[head+"_fc1_w"]
    b = S[head+"_fc1_b"]
    V = S[head+"_fc2_w"]
    c = S[head+"_fc2_b"]
    active = np.all(U >= 0, axis=1) & (b >= 0)
    inactive = np.all(U <= 0, axis=1) & (b <= 0)
    nonlinear = np.flatnonzero(~(active | inactive))
    rows = slice(start, start+8)

    # Copy every genuinely nonlinear unit without alteration.
    n = len(nonlinear)
    cols = slice(cursor, cursor+n)
    F1[cols] = U[nonlinear]
    b1[cols] = b[nonlinear]
    F2[rows, cols] = V[:,nonlinear]
    assert np.array_equal(F1[cols], U[nonlinear])
    assert np.array_equal(b1[cols], b[nonlinear])
    cursor += n

    # Collapse all always-active units into L*g + d.
    L = V[:,active] @ U[active]
    d = c + V[:,active] @ b[active]

    # For g >= 0:
    # relu((L_k+s)*g) - relu(s*g) = L_k*g,
    # where s makes every coordinate of every L_k+s nonnegative.
    s = np.maximum(0.0, -L.min(axis=0))
    block = slice(cursor, cursor+9)
    F1[cursor:cursor+8] = L + s[None,:]
    F1[cursor+8] = s
    F2[rows, cursor:cursor+8] = np.eye(8)
    F2[rows, cursor+8] = -1.0
    b2[rows] = d
    assert np.all(F1[block] >= 0)

    residual = np.max(np.abs(F2[rows,block] @ F1[block] - L))
    rounded_linear = (
        F2[rows,block].astype(np.float32).astype(np.float64)
        @ F1[block].astype(np.float32).astype(np.float64)
    )
    rounding_residual = np.max(np.abs(rounded_linear - L))
    print(head, "nonlinear units", n, "linear units", 9,
          "weight-identity residual", residual,
          "float32 coefficient-rounding residual", rounding_residual)
    details.append((head, nonlinear.tolist(), cursor, cursor+9))
    cursor += 9

assert cursor == 53
arrays = dict(fc1_w=F1, fc1_b=b1, fc2_w=F2, fc2_b=b2)
for name, a in arrays.items():
    assert a.dtype == np.float64 and np.all(np.isfinite(a))
    assert np.max(np.abs(a)) <= 1e6
    print(name, a.shape, "max absolute entry", float(np.max(np.abs(a))))
np.savez("/work/answer.npz", **arrays)
print("Used units:", cursor, "; zero-padded units:", 56-cursor)
print("Construction blocks:", details)
