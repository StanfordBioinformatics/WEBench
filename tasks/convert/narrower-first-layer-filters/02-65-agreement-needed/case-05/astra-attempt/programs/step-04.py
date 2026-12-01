# WHY: Write the final first layer using a weight-only spectral projection, exact RGB-sum preservation, and bounded norm compensation.
import json
import numpy as np

w = np.asarray(W["conv1_w"], dtype=np.float64)
b = np.asarray(W["conv1_b"], dtype=np.float64).copy()

U = np.array([[1.,1.,1.], [1.,0.,-1.], [1.,-2.,1.]])
U /= np.linalg.norm(U, axis=1, keepdims=True)
wc = np.einsum("ac,ocij->oaij", U, w).reshape(32,3,15)

positions = np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
keep = np.flatnonzero(np.abs(positions[:,1]) <= 1)

N = 512
freq = 2*np.pi*np.fft.fftfreq(N)
fy, fx = np.meshgrid(freq, freq, indexing="ij")
beta = 2.6
spectrum = ((2*np.pi/64)**2 + fx*fx + fy*fy)**(-beta/2)
metric_lags = np.fft.ifft2(spectrum).real
metric_lags /= metric_lags[0,0]
delta = positions[:,None,:] - positions[None,:,:]
C = metric_lags[delta[:,:,0] % N, delta[:,:,1] % N]
A = C[np.ix_(keep,keep)]
B = C[np.ix_(keep,np.arange(15))]

# Minimum-metric-norm unit-sum direction and constrained coefficient projection.
q = np.linalg.solve(A, np.ones(9))
q /= q.sum()
P = np.linalg.solve(A, B)
P += q[:,None] * (1.0 - P.sum(axis=0))[None,:]
projected = np.einsum("ts,ocs->oct", P, wc)

dc = wc.sum(axis=2)
base = dc[:,:,None] * q[None,None,:]
residual = projected - base

# Fixed colour metric: luminance, red-blue, and green-magenta components.
colour_weights = np.array([1.0, 0.08, 0.03])
def metric_energy(k, matrix):
    return np.einsum("ocs,st,oct,c->o", k, matrix, k, colour_weights)

source_energy = metric_energy(wc, C)
base_energy = metric_energy(base, A)
residual_energy = metric_energy(residual, A)
raw_gain = np.sqrt(np.maximum(source_energy-base_energy, 0.0) /
                   np.maximum(residual_energy, 1e-30))
# Bound compensation, especially for almost-constant filters.
gain = np.clip(raw_gain, 0.8, 1.5)
converted_basis = base + gain[:,None,None] * residual
converted = np.einsum("ac,oat->oct", U, converted_basis).reshape(32,3,3,3)
converted = np.ascontiguousarray(converted, dtype=np.float64)

assert converted.shape == (32,3,3,3)
assert b.shape == (32,)
assert np.isfinite(converted).all() and np.isfinite(b).all()
assert np.max(np.abs(converted)) <= 1e6
np.savez("/work/answer.npz", conv1_w=converted, conv1_b=b)

embedded = np.zeros_like(wc)
embedded[:,:,keep] = converted_basis
relative_error = np.sqrt(metric_energy(wc-embedded,C) / source_energy)
energy_ratio = metric_energy(converted_basis,A) / source_energy
dc_error = float(np.max(np.abs(converted.sum(axis=(2,3))-w.sum(axis=(2,3)))))
report = {
    "design": "DC-constrained Fourier-weighted projection with bounded zero-sum norm compensation",
    "spectral_exponent": beta,
    "colour_metric": colour_weights.tolist(),
    "gain": gain.tolist(),
    "relative_weight_metric_error": relative_error.tolist(),
    "weighted_energy_ratio": energy_ratio.tolist(),
    "max_rgb_sum_error": dc_error,
    "bias_unchanged": bool(np.array_equal(b, np.asarray(W["conv1_b"]))),
    "network_evaluations": 0
}
with open("/work/design_report.json","w") as f:
    json.dump(report, f, indent=2)

np.set_printoptions(precision=5, suppress=True, linewidth=150)
print("Written: /work/answer.npz")
print("Shapes/dtypes:", converted.shape, converted.dtype, b.shape, b.dtype)
print("Maximum absolute weight:", np.max(np.abs(converted)))
print("Maximum RGB-sum discrepancy:", dc_error)
print("Biases unchanged:", report["bias_unchanged"])
print("Per-filter compensation:", gain)
print("Per-filter weighted-energy ratio:", energy_ratio)
print("Relative coefficient-metric error: min/median/max",
      np.min(relative_error), np.median(relative_error), np.max(relative_error))
print("No images, activations, logits, or scores were used.")
