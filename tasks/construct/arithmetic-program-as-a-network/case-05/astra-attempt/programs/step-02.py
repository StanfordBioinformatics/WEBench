# WHY: Compile the symbolic clip identity into tied recurrent weights; this does not evaluate any input sequence.
import os
import numpy as np

A, B, c, C, d = (
    np.asarray(W[name], dtype=np.float64)
    for name in ("A", "B", "c", "C", "d")
)
n = A.shape[0]
offset = c - np.sum(A, axis=0)

target = {
    "W": np.block([[A, A], [-A, -A]]),
    "U": np.concatenate([B, B], axis=1),
    "b": np.concatenate([offset + 1.0, offset - 1.0]),
    "V": np.concatenate([C, -C], axis=0),
    "o": d - np.sum(C, axis=0),
    "h0": np.concatenate([np.ones(n), np.zeros(n)]),
}
expected = {
    "W": (640, 640), "U": (4, 640), "b": (640,),
    "V": (640, 8), "o": (8,), "h0": (640,),
}
for name, array in target.items():
    assert array.shape == expected[name]
    assert array.dtype == np.float64
    assert np.all(np.isfinite(array))

os.makedirs("/work", exist_ok=True)
np.savez("/work/answer.npz", **target)

print("Saved /work/answer.npz")
print("Weight parameters:", sum(a.size for k, a in target.items() if k != "h0"))
print("Initial-state entries:", target["h0"].size)
print("Source A spectral norm:", float(np.linalg.norm(A, ord=2)))
print("No network evaluations performed.")
