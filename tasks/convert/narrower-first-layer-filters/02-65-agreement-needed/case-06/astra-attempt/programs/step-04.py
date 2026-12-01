# WHY: CONSTRUCT — derive and save a constrained weight-only 3x5-to-3x3 projection.
# Fixed metric: radial spectral powers 2.5 (common colour) and 3.1 (colour differences),
# with relative colour-difference weight 0.08. No examples or network evaluations.
import numpy as np
from scipy.linalg import block_diag

D = np.load("/work/source_weights.npz")
K = D["conv1_w"].astype(np.float64)
bias = D["conv1_b"].astype(np.float64)
Q = np.array([[1,1,1], [1,-1,0], [1,1,-2]], dtype=np.float64)
Q /= np.linalg.norm(Q, axis=1, keepdims=True)
source = np.einsum("ac,ocuv->oauv", Q, K).reshape(32,45)

pos = np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
inner = np.flatnonzero(np.abs(pos[:,1]) <= 1)
J = np.concatenate([inner + 15*c for c in range(3)])
A = np.kron(np.eye(3), np.ones((9,1)))
S = np.kron(np.eye(3), np.ones((15,1)))
sums = source @ S

# Average pairwise support coverage on the specified stride-2, 64x64 geometry.
centres = 2*np.arange(32)
coverage = np.ones((15,15), dtype=np.float64)
for axis in (0,1):
    valid = ((centres[:,None]+pos[None,:,axis] >= 0) &
             (centres[:,None]+pos[None,:,axis] < 64)).astype(np.float64)
    coverage *= valid.T @ valid / 32

N = 1024
freq = 2*np.pi*np.fft.fftfreq(N)
fy, fx = np.meshgrid(freq, freq, indexing="ij")
radius2 = fx*fx + fy*fy + (2*np.pi/128)**2
delta = pos[:,None,:] - pos[None,:,:]
def spatial_metric(power):
    cov = np.fft.ifft2(radius2**(-power/2)).real
    cov /= cov[0,0]
    return cov[delta[:,:,0] % N, delta[:,:,1] % N] * coverage

C = block_diag(spatial_metric(2.5),
               0.08*spatial_metric(3.1),
               0.08*spatial_metric(3.1))
T = C[np.ix_(J,J)]

# Minimum metric-distance projection, constrained to preserve all three sums.
P = np.linalg.solve(T, (source @ C[:,J]).T).T
invA = np.linalg.solve(T, A)
sum_map = np.linalg.solve(A.T @ invA, invA.T)
base = sums @ sum_map
projected = P + (sums - P @ A) @ sum_map
free = projected - base

# On the fixed-sum affine space, restore each source filter's metric norm.
# The fixed-sum minimum-norm component and free component are T-orthogonal.
src_energy = np.einsum("oi,ij,oj->o", source, C, source)
base_energy = np.einsum("oi,ij,oj->o", base, T, base)
free_energy = np.einsum("oi,ij,oj->o", free, T, free)
assert np.all(src_energy > base_energy)
assert np.all(free_energy > 0)
gain = np.sqrt((src_energy-base_energy)/free_energy)
target = base + gain[:,None]*free

target_rgb = np.einsum("ac,oauv->ocuv", Q, target.reshape(32,3,3,3))
target_rgb = np.ascontiguousarray(target_rgb, dtype=np.float64)
np.savez("/work/answer.npz", conv1_w=target_rgb, conv1_b=bias)

def distance(V):
    return (src_energy + np.einsum("oi,ij,oj->o", V,T,V)
            - 2*np.einsum("oi,ij,oj->o", source,C[:,J],V))
crop = source[:,J]
tgt_energy = np.einsum("oi,ij,oj->o", target,T,target)
print("Free-component gains:", np.round(gain,4))
print("Total weighted squared coefficient errors:")
print("  centre crop:", float(distance(crop).sum()))
print("  sum-constrained projection:", float(distance(projected).sum()))
print("  norm-and-sum-constrained projection:", float(distance(target).sum()))
print("Maximum per-colour sum error:",
      float(np.max(np.abs(target_rgb.sum((2,3))-K.sum((2,3))))))
print("Maximum relative metric-norm-squared error:",
      float(np.max(np.abs(tgt_energy/src_energy-1))))
print("Bias unchanged:", np.array_equal(bias,D["conv1_b"]))
print("Largest absolute weight:", float(np.max(np.abs(target_rgb))))
print("File arrays:", [(k, v.shape, str(v.dtype))
                       for k,v in np.load("/work/answer.npz").items()])
