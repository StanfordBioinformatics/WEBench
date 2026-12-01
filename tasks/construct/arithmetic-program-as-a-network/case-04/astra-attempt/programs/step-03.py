# WHY: Construction — compile the clipping identity directly into tied weights; inspect weights only.
import numpy as np

A = np.asarray(W["A"], dtype=np.float64)
B = np.asarray(W["B"], dtype=np.float64)
c = np.asarray(W["c"], dtype=np.float64)
C = np.asarray(W["C"], dtype=np.float64)
d = np.asarray(W["d"], dtype=np.float64)
n = A.shape[0]

base_bias = c - np.sum(A, axis=0)
tensors = {
    "W": np.block([[A, A], [-A, -A]]),
    "U": np.concatenate([B, B], axis=1),
    "b": np.concatenate([base_bias + 1.0, base_bias - 1.0]),
    "V": np.concatenate([C, -C], axis=0),
    "o": d - np.sum(C, axis=0),
    "h0": np.concatenate([np.ones(n), np.zeros(n)]),
}

shapes = {
    "W": (640, 640), "U": (4, 640), "b": (640,),
    "V": (640, 8), "o": (8,), "h0": (640,),
}
for name, tensor in tensors.items():
    assert tensor.shape == shapes[name]
    assert tensor.dtype == np.float64
    assert np.isfinite(tensor).all()

parameter_count = sum(v.size for k, v in tensors.items() if k != "h0")
assert parameter_count == 417928
np.savez("/work/answer.npz", **tensors)

print("Saved /work/answer.npz")
print("Target parameters excluding h0:", parameter_count)
print("Initial-state entries:", tensors["h0"].size)
print("Coefficient spectral norm ||A||_2:", float(np.linalg.norm(A, ord=2)))
