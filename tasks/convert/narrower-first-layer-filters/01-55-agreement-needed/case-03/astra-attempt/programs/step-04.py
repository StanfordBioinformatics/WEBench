# WHY: Construct the reduced kernels by coefficient-space projection, preserving
# RGB sums and compensating lost spectral energy. No inputs or networks are run.
import numpy as np

w = np.asarray(W["conv1_w"], dtype=np.float64)
b = np.asarray(W["conv1_b"], dtype=np.float64)
Q = np.array([[1,1,1], [1,0,-1], [1,-2,1]], dtype=np.float64)
Q /= np.linalg.norm(Q, axis=1, keepdims=True)
old = np.einsum("ac,ocuv->oauv", Q, w).reshape(32,3,15)

coords = np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
keep = np.flatnonzero(np.abs(coords[:,1]) <= 1)
centres = np.array([(2*y,2*x) for y in range(32) for x in range(32)])
locations = centres[:,None,:] + coords[None,:,:]
valid = np.all((locations >= 0) & (locations < 64), axis=2).astype(float)
padding_metric = valid.T @ valid / len(centres)

N = 512
freq = 2*np.pi*np.fft.fftfreq(N)
r2 = freq[:,None]**2 + freq[None,:]**2
delta = coords[:,None,:] - coords[None,:,:]

def spatial_metric(alpha):
    # Fixed analytic spectrum, with half-pixel Gaussian roll-off.
    S = (r2 + (2*np.pi/64)**2)**(-alpha/2) * np.exp(-0.5**2*r2)
    cov = np.fft.ifft2(S).real
    cov /= cov[0,0]
    return cov[delta[:,:,0] % N, delta[:,:,1] % N] * padding_metric

metrics = np.array([spatial_metric(a) for a in (2.0,2.5,2.5)])
colour_energy = np.array([1.0, 0.06, 0.02])
small = metrics[:,keep,:][:,:,keep]

projected = np.empty((32,3,9))
base = np.empty_like(projected)
transforms = []
for c in range(3):
    A = small[c]
    cross = metrics[c][np.ix_(keep, np.arange(15))]
    T = np.linalg.solve(A, cross)
    z = np.linalg.solve(A, np.ones(9))
    z /= z.sum()
    # The following rank-one correction enforces exact kernel sums.
    T += z[:,None] * (1-T.sum(axis=0))[None,:]
    projected[:,c,:] = old[:,c,:] @ T.T
    base[:,c,:] = old[:,c,:].sum(axis=1)[:,None] * z[None,:]
    transforms.append(T)

def energy(v, C):
    return np.einsum("oci,cij,ocj,c->o",v,C,v,colour_energy)

source_energy = energy(old, metrics)
base_energy = energy(base, small)
residual = projected-base
residual_energy = energy(residual, small)
# The base is metric-orthogonal to every zero-sum kernel. Scaling the residual
# restores lost energy while retaining the exact DC constraints.
gain = np.sqrt(np.maximum(
    (source_energy-base_energy)/np.maximum(residual_energy,1e-30), 1.0))
new_modes = base + gain[:,None,None]*residual
new_w = np.einsum("ac,oauv->ocuv", Q, new_modes.reshape(32,3,3,3))
new_w = np.ascontiguousarray(new_w, dtype=np.float64)
new_b = b.copy()

assert new_w.shape == (32,3,3,3)
assert new_b.shape == (32,)
assert np.isfinite(new_w).all() and np.isfinite(new_b).all()
assert max(np.abs(new_w).max(),np.abs(new_b).max()) <= 1e6
np.savez("/work/answer.npz", conv1_w=new_w, conv1_b=new_b)

# Weight-only diagnostics, including two elementary coefficient baselines.
def relative_error(v):
    embedded = np.zeros_like(old)
    embedded[:,:,keep] = v
    return energy(embedded-old,metrics).sum()/source_energy.sum()

cropped = old[:,:,keep].copy()
folded = w[:,:,:,1:4].copy()
folded[:,:,:,0] += w[:,:,:,0]
folded[:,:,:,2] += w[:,:,:,4]
folded_modes = np.einsum("ac,ocuv->oauv",Q,folded).reshape(32,3,9)

print("Residual gains:",np.round(gain,4))
print("Relative spectral coefficient error:")
print("  crop",relative_error(cropped))
print("  nearest-column folding",relative_error(folded_modes))
print("  DC-constrained projection",relative_error(projected))
print("  submitted energy-corrected projection",relative_error(new_modes))
print("Energy ratios:",np.round(energy(new_modes,small)/source_energy,6))
print("Maximum RGB sum error:",
      np.max(np.abs(new_w.sum(axis=(2,3))-w.sum(axis=(2,3)))))
print("Biases identical:",np.array_equal(new_b,b))
print("Maximum absolute submitted weight:",np.abs(new_w).max())
print("Saved /work/answer.npz")
np.savez("/work/projection_diagnostics.npz",
         transforms=np.array(transforms), metrics=metrics, gains=gain,
         source_energy=source_energy, target_energy=energy(new_modes,small))
