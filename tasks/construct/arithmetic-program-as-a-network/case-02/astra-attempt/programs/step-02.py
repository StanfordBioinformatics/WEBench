# WHY: Construct the exact symbolic compilation and assess roundoff from coefficients only.
import os
import numpy as np

A, B, c, C, d = [np.asarray(W[k], dtype=np.float64)
                 for k in ("A", "B", "c", "C", "d")]
R = float(np.asarray(W["radius"])[0])
n = A.shape[0]
ones = np.ones(n, dtype=np.float64)
base = c - ones @ A

target = {
    "W": np.block([[A, A], [-A, -A]]),
    "U": np.concatenate((B, B), axis=1),
    "b": np.concatenate((base + 1.0, base - 1.0)),
    "V": np.concatenate((C, -C), axis=0),
    "o": d - ones @ C,
    "h0": np.concatenate((ones, np.zeros(n, dtype=np.float64))),
}
shapes = {
    "W": (640, 640), "U": (4, 640), "b": (640,),
    "V": (640, 8), "o": (8,), "h0": (640,),
}
for name in target:
    target[name] = np.ascontiguousarray(target[name], dtype=np.float64)
    assert target[name].shape == shapes[name]
    assert target[name].dtype == np.float64
    assert np.all(np.isfinite(target[name]))

# These checks compare parameter blocks, not network behavior.
assert np.array_equal(target["W"][:n, :n], A)
assert np.array_equal(target["W"][:n, n:], A)
assert np.array_equal(target["W"][n:, :n], -A)
assert np.array_equal(target["W"][n:, n:], -A)
assert np.array_equal(target["U"][:, :n], B)
assert np.array_equal(target["U"][:, n:], B)
assert np.array_equal(target["V"][:n], C)
assert np.array_equal(target["V"][n:], -C)
assert np.array_equal(target["h0"][:n] - target["h0"][n:] - 1.0,
                      np.zeros(n))

os.makedirs("/work", exist_ok=True)
np.savez("/work/answer.npz", **target)
print("Saved /work/answer.npz")
print("NN parameters:", sum(v.size for k, v in target.items() if k != "h0"))
print("Initial-state parameters:", target["h0"].size)
print("All structural checks passed.")

# Conservative standard float64 roundoff estimate over the entire input domain.
# E bounds decoded-state error versus a float64 source implementation.
# H bounds every encoded hidden coordinate; neither is a network activation.
u = np.finfo(np.float64).eps / 2.0
def gamma(k):
    return (k * u) / (1.0 - k * u)

safety = 1.0 + 1e-12
acol = np.sum(np.abs(A), axis=0) * safety
bcol = np.sum(np.abs(B), axis=0) * safety
bias_abs = np.maximum(np.abs(target["b"][:n]), np.abs(target["b"][n:]))
bias_round = gamma(326) * (acol + np.abs(c) + 1.0)
source_round = gamma(326) * (acol + bcol + np.abs(c))
L_measured = float(np.linalg.norm(A, ord=2))
L = L_measured * safety + 1e-12

E, H = 0.0, 1.0
for _ in range(24):
    local = gamma(650) * (2.0 * H * acol + bcol + bias_abs) + bias_round
    old_E = E
    E = L * old_E + 2.0 * np.linalg.norm(local) + np.linalg.norm(source_round)
    H = R * safety + L * old_E + float(np.max(local))

ccol = np.sum(np.abs(C), axis=0) * safety
output_bound = (
    E * np.linalg.norm(C, axis=0) * safety
    + 2.0 * gamma(326) * (ccol + np.abs(d))
    + gamma(650) * (2.0 * H * ccol + np.abs(target["o"]))
)
print("A spectral norm:", L_measured)
print("24-step decoded-state error bound estimate:", E)
print("Final maximum output-error bound estimate:", float(np.max(output_bound)))
print("No network or formal-program sequence was evaluated.")
