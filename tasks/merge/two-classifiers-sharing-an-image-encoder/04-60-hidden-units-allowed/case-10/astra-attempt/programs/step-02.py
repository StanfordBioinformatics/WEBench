# WHY: Construct an algebraically equivalent head from weights alone, using nonnegativity of pooled features.
import numpy as np

S = np.load('/work/source_weights.npz')
L = np.zeros((14,128), dtype=np.float64)
d = np.zeros(14, dtype=np.float64)
U = np.zeros((60,128), dtype=np.float64)
b = np.zeros(60, dtype=np.float64)
V = np.zeros((14,60), dtype=np.float64)
cursor = 0

for name, start, k in [('A',0,8), ('B',8,6)]:
    u, bias = S[name+'_fc1_w'], S[name+'_fc1_b']
    v, outbias = S[name+'_fc2_w'], S[name+'_fc2_b']
    linear = (u.min(axis=1) >= 0) & (bias >= 0)
    nonlinear = np.flatnonzero(~linear)
    n = len(nonlinear)
    U[cursor:cursor+n] = u[nonlinear]
    b[cursor:cursor+n] = bias[nonlinear]
    V[start:start+k,cursor:cursor+n] = v[:,nonlinear]
    L[start:start+k] = v[:,linear] @ u[linear]
    d[start:start+k] = outbias + v[:,linear] @ bias[linear]
    cursor += n

assert cursor == 36
c = np.maximum(0.0, -L.min(axis=0))
U[cursor:cursor+14] = L + c[None,:]
V[:,cursor:cursor+14] = np.eye(14)
U[cursor+14] = c
V[:,cursor+14] = -1.0

assert np.all(U[cursor:cursor+15] >= 0)
reconstructed_L = V[:,cursor:cursor+15] @ U[cursor:cursor+15]
print("Retained nonlinear units:", cursor)
print("Linear-map units:", 15, "; zero padding:", 9)
print("Weight-level linear-map residual:",
      np.max(np.abs(reconstructed_L - L)))
print("Largest submitted magnitude:",
      max(np.max(np.abs(t)) for t in [U,b,V,d]))

# Quantify coefficient rounding only; this does not evaluate a network.
U32 = U.astype(np.float32).astype(np.float64)
V32 = V.astype(np.float32).astype(np.float64)
print("Float32 coefficient reconstruction residual:",
      np.max(np.abs(V32[:,cursor:cursor+15] @ U32[cursor:cursor+15] - L)))

np.savez('/work/answer.npz', fc1_w=U, fc1_b=b, fc2_w=V, fc2_b=d)

# Fixed synthetic inputs for an optional EXECUTE sanity check, not for fitting.
rng = np.random.default_rng(9)
images = np.zeros((5,3,64,64), dtype=np.float64)
images[0] = -2.0
images[1] = 0.0
images[2] = 2.0
images[3] = rng.uniform(-2.0, 2.0, (3,64,64))
y, x = np.meshgrid(np.linspace(-2,2,64), np.linspace(-2,2,64), indexing='ij')
images[4] = np.stack([x,y,(x+y)/2])
np.save('/work/sanity_inputs.npy', images)
