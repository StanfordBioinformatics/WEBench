# WHY: Compile the clipping identity directly into tied recurrent weights and an affine readout; no network is run.
import os
import numpy as np

A = np.asarray(W["A"], dtype=np.float64)
B = np.asarray(W["B"], dtype=np.float64)
c = np.asarray(W["c"], dtype=np.float64)
C = np.asarray(W["C"], dtype=np.float64)
d = np.asarray(W["d"], dtype=np.float64)
n = 320

# Sum constants in extended precision before storing float64 parameters.
ld = np.longdouble
state_bias = c.astype(ld) - np.sum(A.astype(ld), axis=0)
readout_bias = d.astype(ld) - np.sum(C.astype(ld), axis=0)

target = {
    "W": np.block([[A, A], [-A, -A]]),
    "U": np.concatenate((B, B), axis=1),
    "b": np.concatenate((state_bias + ld(1), state_bias - ld(1))).astype(np.float64),
    "V": np.concatenate((C, -C), axis=0),
    "o": readout_bias.astype(np.float64),
    "h0": np.concatenate((np.ones(n), np.zeros(n))),
}
shapes = {
    "W": (640, 640), "U": (4, 640), "b": (640,),
    "V": (640, 8), "o": (8,), "h0": (640,),
}
for name, value in target.items():
    assert value.shape == shapes[name]
    assert value.dtype == np.float64
    assert np.isfinite(value).all()

os.makedirs("/work", exist_ok=True)
np.savez("/work/answer.npz", **target)
print("Saved /work/answer.npz")
print("NN parameter count:", sum(v.size for k, v in target.items() if k != "h0"))
print("Initial-state entries:", target["h0"].size)
print("A spectral norm (weight-only calculation):", float(np.linalg.norm(A, ord=2)))
print("C spectral norm (weight-only calculation):", float(np.linalg.norm(C, ord=2)))
