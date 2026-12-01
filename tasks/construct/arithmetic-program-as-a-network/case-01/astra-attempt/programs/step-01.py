# WHY: Construct the tied ReLU network algebraically from the formal coefficients; no network execution or fitting.
import numpy as np

A = np.asarray(W["A"], dtype=np.float64)
B = np.asarray(W["B"], dtype=np.float64)
c = np.asarray(W["c"], dtype=np.float64)
C = np.asarray(W["C"], dtype=np.float64)
d = np.asarray(W["d"], dtype=np.float64)

n = 320
one = np.ones(n, dtype=np.float64)
state_offset = one @ A

R = np.block([[A, A], [-A, -A]])
U = np.concatenate([B, B], axis=1)
b = np.concatenate([c - state_offset + one,
                    c - state_offset - one])
V = np.concatenate([C, -C], axis=0)
o = d - one @ C
h0 = np.concatenate([one, np.zeros(n, dtype=np.float64)])

tensors = dict(W=R, U=U, b=b, V=V, o=o, h0=h0)
expected_shapes = {
    "W": (640, 640), "U": (4, 640), "b": (640,),
    "V": (640, 8), "o": (8,), "h0": (640,)
}
for name, value in tensors.items():
    assert value.shape == expected_shapes[name]
    assert value.dtype == np.float64
    assert np.isfinite(value).all()

# Check coefficient assembly only, not any network outputs or activations.
assert np.array_equal(R[:n, :n], A)
assert np.array_equal(R[:n, n:], A)
assert np.array_equal(R[n:, :n], -A)
assert np.array_equal(R[n:, n:], -A)
assert np.array_equal(U[:, :n], B)
assert np.array_equal(U[:, n:], B)
assert np.array_equal(V[:n], C)
assert np.array_equal(V[n:], -C)

np.savez("/work/answer.npz", **tensors)
print("Construction: coefficient-block identities and tensor checks passed.")
print("NN parameter count:", sum(v.size for k, v in tensors.items() if k != "h0"))
print("Initial-state entries:", h0.size)
print("Largest absolute submitted coefficient:",
      max(float(np.max(np.abs(v))) for v in tensors.values()))
print("Supplied preactivation radius bound:", np.asarray(W["radius"]).tolist())
print("Saved /work/answer.npz. No networks were executed.")
