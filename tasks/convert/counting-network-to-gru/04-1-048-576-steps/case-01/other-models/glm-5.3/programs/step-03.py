# WHY: (1) Clean structural analysis of the source weights: readout support, in/out adjacency,
# constant-source units (units with no input and no W in-edges are provably 0 at every step),
# self-loops. (2) Generate probe input sequences following the public law and save them for EXECUTE.
import numpy as np
z = np.load('/work/_public.npz')
W, U, b, V, c = z['W'], z['U'], z['b'], z['V'], z['c']
n = 48
Wnz = (W != 0)
out_units = np.unique(np.nonzero(V)[1])
print("readout support:", out_units.tolist(), len(out_units))
# backward relevance
bwd = np.zeros(n, bool); bwd[out_units] = True
for _ in range(n):
    bwd = bwd | (Wnz[:, bwd].any(1))
print("irrelevant (cannot reach outputs):", [i for i in range(n) if not bwd[i]])
# units with no in-edges at all and no input: identically 0
no_in = np.array([i for i in range(n) if not Wnz[i].any() and not (U[i] != 0).any()])
print("units with no in-edges and no U (identically 0):", no_in.tolist())
print("self-loops:", [(i, W[i, i]) for i in range(n) if W[i, i] != 0])
print("in-degree per unit:", {i: int(Wnz[i].sum()) for i in range(n)})
# print clean per-unit info again, grouped
for i in range(n):
    ins = np.nonzero(W[i])[0]
    print(f"u{i}: b={b[i]:g} U={U[i]} reads={[(int(j), W[i,j]) for j in ins]}")
# probe inputs: 4 sequences x 4096 steps, public law
rng = np.random.default_rng(0)
k, T = 4, 4096
X = np.zeros((k, T, 3))
for s in range(k):
    X[s, :, 0] = rng.choice([-1.0, 1.0], T)
    X[s, :, 1] = rng.choice([-1.0, 1.0], T)
    kk = rng.integers(0, 128, T)
    X[s, :, 2] = (2 * kk - 127) / 128.0
np.save('/work/in1.npy', X)
print("saved /work/in1.npy", X.shape)
