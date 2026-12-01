# WHY: Analytically compile the clipping identity into tied weights; inspect coefficients only.
import numpy as np

with np.load("/work/formal_coefficients.npz") as spec:
    A, B, c, C, d = [spec[name].copy() for name in ("A", "B", "c", "C", "d")]
    R = float(spec["radius"][0])

n = A.shape[0]
assert R > 0
k = float(2.0 ** np.floor(np.log2(2.0 / R)))
while k * R >= 2.0:
    k *= 0.5
alpha = 1.0 / (2.0 * k)

weights = {
    "W": np.block([[0.5*A, 0.5*A], [-0.5*A, -0.5*A]]),
    "U": np.concatenate([k*B, k*B], axis=1),
    "b": np.concatenate([2.0 + k*(c+1.0), 2.0 + k*(c-1.0)]),
    "V": np.concatenate([alpha*C, -alpha*C], axis=0),
    "o": d.copy(),
    "h0": np.full(2*n, k-1.0, dtype=np.float64),
}
shapes = {
    "W": (640,640), "U": (4,640), "b": (640,),
    "V": (640,8), "o": (8,), "h0": (640,),
}
for name in weights:
    weights[name] = np.asarray(weights[name], dtype=np.float64)
    assert weights[name].shape == shapes[name]
    assert np.isfinite(weights[name]).all()

np.savez("/work/answer.npz", **weights)
print("Construction block: saved /work/answer.npz")
print("Scale k:", k, "decoding factor:", alpha)
print("Certified activation-argument interval:", (2.0-k*R, 2.0+k*R))
print("Coefficient spectral norm ||A||_2:", float(np.linalg.norm(A, 2)))
print("Readout spectral norm ||C||_2:", float(np.linalg.norm(C, 2)))
print("Parameters excluding initial state:",
      sum(a.size for name, a in weights.items() if name != "h0"))
