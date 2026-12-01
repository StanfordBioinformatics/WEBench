# WHY: Write the selected analytic 3x3 conversion and verify its tensor invariants; no network is run.
import numpy as np
import json

d = np.load("/work/source_weights.npz")
old = d["conv1_w"].astype(np.float64)
w = old.reshape(32,3,15)
pos = np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
idx = np.flatnonzero(np.abs(pos[:,1]) <= 1)

# Low-frequency kernel metric: regularized inverse-square spectrum
# with a fixed half-pixel Gaussian taper.
N = 512
omega = 2*np.pi*np.fft.fftfreq(N)
r2 = omega[:,None]**2 + omega[None,:]**2
spectrum = np.exp(-0.25*r2)/(r2+(2*np.pi/64)**2)
corr = np.fft.ifft2(spectrum).real
corr /= corr[0,0]
delta = pos[:,None,:]-pos[None,:,:]
C = corr[delta[:,:,0]%N,delta[:,:,1]%N]

# Exact co-visibility of taps on the specified stride-two, zero-padded grid.
centers = 2*np.arange(32)
visibility = np.array([
    np.outer((centers+y>=0)&(centers+y<64),
             (centers+x>=0)&(centers+x<64)).ravel()
    for y,x in pos
], dtype=np.float64)
C *= visibility@visibility.T/1024.0
A = C[np.ix_(idx,idx)]

# Constrained projection: preserve each output filter's sum in each RGB channel.
q = np.linalg.solve(A,np.ones(9))
q /= q.sum()
P = np.linalg.solve(A,C[idx,:])
P += q[:,None]*(1-P.sum(axis=0))[None,:]
projected = w@P.T
base = w.sum(axis=2)[:,:,None]*q[None,None,:]
ac = projected-base

# Colour-weighted kernel norm; this is a fixed design metric, not measured data.
rgb = np.array([[1.,.95,.90],[.95,1.,.94],[.90,.94,1.]])
def norm2(v,G):
    return np.einsum("oci,cd,odj,ij->o",v,rgb,v,G)

source_norm2 = norm2(w,C)
base_norm2 = norm2(base,A)
ac_norm2 = norm2(ac,A)
assert np.all(source_norm2 > base_norm2)
assert np.all(ac_norm2 > 0)
gain = np.sqrt((source_norm2-base_norm2)/ac_norm2)
new = (base+gain[:,None,None]*ac).reshape(32,3,3,3)
bias = d["conv1_b"].astype(np.float64).copy()

assert new.dtype == np.float64 and bias.dtype == np.float64
assert np.isfinite(new).all() and np.isfinite(bias).all()
assert np.max(np.abs(new)) <= 1e6 and np.max(np.abs(bias)) <= 1e6
np.savez("/work/answer.npz",conv1_w=new,conv1_b=bias)

u = new.reshape(32,3,9)
cross = np.einsum("oci,cd,odj,ij->o",w,rgb,u,C[:,idx])
relative_error = np.sum(source_norm2+norm2(u,A)-2*cross)/source_norm2.sum()
print("Saved /work/answer.npz")
print("Shapes:",new.shape,bias.shape)
print("Maximum absolute coefficient:",np.max(np.abs(new)))
print("RGB-sum discrepancy:",np.max(np.abs(u.sum(axis=2)-w.sum(axis=2))))
print("Relative kernel-norm discrepancy:",
      np.max(np.abs(norm2(u,A)/source_norm2-1)))
print("Full-grid relative weighted kernel error:",relative_error)
print("Biases exactly unchanged:",np.array_equal(bias,d["conv1_b"]))

with open("/work/design.json","w") as f:
    json.dump({
        "method":"padding-aware spectral projection with exact RGB sums and per-filter metric norms",
        "spectral_power":2,
        "gaussian_sigma_pixels":0.5,
        "frequency_regularizer":float(2*np.pi/64),
        "quadrature_grid":512,
        "rgb_metric":rgb.tolist(),
        "biases":"unchanged",
        "relative_weighted_kernel_error":float(relative_error),
        "network_executions":0
    },f,indent=2)
