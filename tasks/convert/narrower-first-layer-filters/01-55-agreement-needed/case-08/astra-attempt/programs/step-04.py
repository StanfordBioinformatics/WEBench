# WHY: Construct the final 3x3 layer by an analytic, weight-only spectral projection.
# The metric and transformation are fixed here; no network behavior is used.
import numpy as np
from scipy.linalg import solve

z = np.load("/work/source_weights.npz")
w = z["conv1_w"].reshape(32,3,15)
b = z["conv1_b"].astype(np.float64)
coords = np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
inside = np.flatnonzero(np.abs(coords[:,1]) <= 1)

# Fixed spatial metric: power-law spectrum with a bilinear pixel aperture.
N = 256
f = np.fft.fftfreq(N)
fy, fx = np.meshgrid(f, f, indexing="ij")
spectrum = (fx*fx + fy*fy + (1/64)**2)**(-2.6/2)
spectrum *= (np.sinc(fx)*np.sinc(fy))**4
cov = np.fft.ifft2(spectrum).real
cov /= cov[0,0]
delta = coords[:,None,:] - coords[None,:,:]
C = cov[delta[:,:,0] % N, delta[:,:,1] % N]

# Exact support-occupancy factors for the 32x32, stride-two output grid.
centres = 2*np.arange(32)
valid_y = ((centres[:,None] + coords[None,:,0] >= 0) &
           (centres[:,None] + coords[None,:,0] < 64)).astype(float)
valid_x = ((centres[:,None] + coords[None,:,1] >= 0) &
           (centres[:,None] + coords[None,:,1] < 64)).astype(float)
C *= (valid_y.T @ valid_y / 32) * (valid_x.T @ valid_x / 32)

# Fixed RGB metric: correlated luminance, with smaller opponent-colour energies.
R = np.array([[1.0,0.95,0.90],
              [0.95,1.0,0.95],
              [0.90,0.95,1.0]])
A = C[np.ix_(inside,inside)]
B = C[np.ix_(inside,np.arange(15))]
P = solve(A,B,assume_a="pos")
r = solve(A,np.ones(9),assume_a="pos")
r /= r.sum()
# Constrain the projection to preserve each input-channel coefficient sum.
P += np.outer(r, np.ones(15)-P.sum(axis=0))
v = w @ P.T

def energy(k, metric):
    return np.einsum("oci,cd,ij,odj->o", k, R, metric, k)

# Metric-orthogonal decomposition into a fixed-DC part and a zero-sum part.
base = w.sum(axis=2)[:,:,None] * r[None,None,:]
residual = v - base
Es = energy(w,C)
Ep = energy(v,A)
Er = energy(residual,A)
gains = np.sqrt(1 + np.maximum(Es-Ep,0)/np.maximum(Er,1e-15))
gains = np.minimum(gains,1.4)  # fixed conservative cap
v = base + gains[:,None,None]*residual

answer = v.reshape(32,3,3,3).astype(np.float64)
np.savez("/work/answer.npz", conv1_w=answer, conv1_b=b)
np.savez("/work/conversion_diagnostics.npz",
         projection=P, spatial_metric=C, color_metric=R, gains=gains)

expanded = np.zeros_like(w)
expanded[:,:,inside] = v
print("Final shapes:", answer.shape, b.shape)
print("All finite:", bool(np.isfinite(answer).all() and np.isfinite(b).all()))
print("Largest absolute weight:", float(np.max(np.abs(answer))))
print("Maximum RGB kernel-sum error:",
      float(np.max(np.abs(v.sum(axis=2)-w.sum(axis=2)))))
print("Biases exactly preserved:", bool(np.array_equal(b,z["conv1_b"])))
print("Zero-sum energy-restoration gains:", np.round(gains,4))
print("Final/source spectral norm ratios:",np.round(np.sqrt(energy(v,A)/Es),4))
print("Relative coefficient-error norms in the fixed metric:",
      np.round(np.sqrt(energy(w-expanded,C)/Es),4))
print("Minimum metric eigenvalues:",
      float(np.linalg.eigvalsh(C).min()),float(np.linalg.eigvalsh(R).min()))
np.save("/work/zero_image.npy",np.zeros((1,3,64,64),dtype=np.float32))
