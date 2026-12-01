# WHY: construct_and_bound — compile the clipping identity into tied weights
# and estimate floating-point error using coefficient norms only; no network runs.
import numpy as np
import os

A = np.asarray(W["A"])
B = np.asarray(W["B"])
c = np.asarray(W["c"])
C = np.asarray(W["C"])
d = np.asarray(W["d"])
radius = float(W["radius"][0])
n = A.shape[0]

scale = float(2.0 ** np.floor(np.log2(radius)))
assert scale == 8.0
assert radius < 2.0 * scale

half_A = A * 0.5
scaled_B = B / scale
readout = C * (scale / 2.0)

params = {
    "W": np.block([[half_A, half_A], [-half_A, -half_A]]),
    "U": np.concatenate([scaled_B, scaled_B], axis=1),
    "b": np.concatenate([
        (2.0 + 1.0 / scale) + c / scale,
        (2.0 - 1.0 / scale) + c / scale,
    ]),
    "V": np.concatenate([readout, -readout], axis=0),
    "o": d.copy(),
    "h0": np.zeros(2 * n, dtype=np.float64),
}
expected_shapes = {
    "W": (640, 640), "U": (4, 640), "b": (640,),
    "V": (640, 8), "o": (8,), "h0": (640,),
}
for name, arr in params.items():
    assert arr.shape == expected_shapes[name]
    assert arr.dtype == np.float64
    assert np.all(np.isfinite(arr))

os.makedirs("/work", exist_ok=True)
np.savez("/work/answer.npz", **params)

# Weight-only numerical analysis: clipping is 1-Lipschitz.
norm_A = float(np.linalg.svd(A, compute_uv=False)[0]) + 1e-10
norm_C = float(np.linalg.svd(C, compute_uv=False)[0]) + 1e-10
u = np.finfo(np.float64).eps / 2.0
gamma = (2048.0 * u) / (1.0 - 2048.0 * u)

def col_abs_max(M):
    return float(np.max(np.sum(np.abs(M), axis=0)))

target_magnitude = (
    col_abs_max(params["W"]) +
    col_abs_max(params["U"]) +
    float(np.max(np.abs(params["b"])))
)
# Includes conservative allowances for bias construction and activation rounding.
target_local = gamma * target_magnitude + 16.0 * u
source_local = gamma * (
    col_abs_max(A) + col_abs_max(B) + float(np.max(np.abs(c)))
)
gain = float(np.sum(norm_A ** np.arange(24)))
state_error_envelope = (
    np.sqrt(n) * (scale * target_local + source_local) * gain
)
readout_error_envelope = gamma * (
    col_abs_max(params["V"]) + col_abs_max(C) +
    2.0 * float(np.max(np.abs(d)))
)
output_error_envelope = (
    norm_C * state_error_envelope + readout_error_envelope
)
branch_margin = 2.0 - radius / scale

print("Saved /work/answer.npz")
print("Weight count excluding h0:",
      sum(arr.size for name, arr in params.items() if name != "h0"))
print("Scale:", scale)
print("Distance from triangle wrap boundaries:", branch_margin)
print("Padded spectral norm of A:", norm_A)
print("Padded spectral norm of C:", norm_C)
print("24-step norm amplification sum:", gain)
print("Conservative float64 output-error envelope:", output_error_envelope)
print("Branch perturbation envelope:",
      norm_A * state_error_envelope / scale + target_local)
assert norm_A * state_error_envelope / scale + target_local < branch_margin
assert output_error_envelope < 1e-7
