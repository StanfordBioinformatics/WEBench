# WHY: Compile the clipping identity directly from the formal coefficients.
# All calculations concern weights and uniform bounds; no network is run.
import numpy as np

A = np.asarray(W["A"], dtype=np.float64)
B = np.asarray(W["B"], dtype=np.float64)
c = np.asarray(W["c"], dtype=np.float64)
C = np.asarray(W["C"], dtype=np.float64)
d = np.asarray(W["d"], dtype=np.float64)
R = float(np.asarray(W["radius"]).item())

n = A.shape[0]
q = np.float64(0.125)
assert n == 320 and 0.0 < q * R < 2.0

# Hidden order: [h_minus, h_plus]; decoded state = 4*(h_minus-h_plus).
target_W = np.block([[A * 0.5, A * 0.5],
                     [-A * 0.5, -A * 0.5]])
target_U = np.concatenate([q * B, q * B], axis=1)
target_b = np.concatenate([q * (c - 1.0), q * (c + 1.0)])
target_V = np.concatenate([4.0 * C, -4.0 * C], axis=0)
target_o = d.copy()
target_h0 = np.zeros(2 * n, dtype=np.float64)

tensors = dict(W=target_W, U=target_U, b=target_b,
               V=target_V, o=target_o, h0=target_h0)
expected = dict(W=(640, 640), U=(4, 640), b=(640,),
                V=(640, 8), o=(8,), h0=(640,))
for name, arr in tensors.items():
    assert arr.shape == expected[name] and arr.dtype == np.float64
    assert np.isfinite(arr).all()

np.savez("/work/answer.npz", **tensors)

print("Saved /work/answer.npz")
print("NN parameter count:", sum(arr.size for name, arr in tensors.items() if name != "h0"))
print("Initial-state entries:", target_h0.size)
print("Uniform phase bound:", q * R)
print("Margin to nearest unwanted fold:", 2.0 - q * R)

# Conservative, coefficient-only float64 forward-error estimate.
# gamma bounds scalar dot-product and addition rounding.
unit = np.finfo(np.float64).eps / 2.0
def gamma(k):
    return (k * unit) / (1.0 - k * unit)

ma = float(np.max(np.sum(np.abs(A), axis=0)))
mb = float(np.max(np.sum(np.abs(B), axis=0)))
mc = float(np.max(np.abs(c)))
phase_error = (
    gamma(650) * (ma + q * mb + q * (mc + 1.0))
    + unit * q * (mc + 1.0)
    + 16.0 * unit
)
local_compiled_error = np.sqrt(n) * phase_error / q
local_source_error = np.sqrt(n) * gamma(330) * (ma + mb + mc)

sigma = float(np.linalg.svd(A, compute_uv=False)[0]) + 1e-10
growth_sum = sum(sigma ** k for k in range(24))
readout_gain = float(np.max(np.sqrt(np.sum(C * C, axis=0))))
readout_roundoff = gamma(650) * (
    8.0 * float(np.max(np.sum(np.abs(C), axis=0)))
    + float(np.max(np.abs(d)))
)
source_readout_roundoff = gamma(330) * (
    float(np.max(np.sum(np.abs(C), axis=0)))
    + float(np.max(np.abs(d)))
)
error_estimate = (
    (local_compiled_error + local_source_error) * growth_sum * readout_gain
    + readout_roundoff + source_readout_roundoff
)
print("Inflated spectral norm of A:", sigma)
print("Coefficient-only conservative output roundoff estimate:", error_estimate)
print("No input sequences or network activations were evaluated.")
