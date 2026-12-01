# WHY: Load source arrays from _public.npz and undo the power-of-two unit
# rescaling (h'_j = 2^k h_j), to reveal the hand-built half-integer weights.
import numpy as np
d = np.load('/work/_public.npz')
print("keys:", list(d.keys()))
W = d['W']; U = d['U']; b = d['b']; V = d['V']; c = d['c']
np.save('/work/src.npy', np.array([W,U,b,V,c], dtype=object), allow_pickle=True)
n = W.shape[0]
print("shapes:", W.shape, U.shape, b.shape, V.shape, c.shape)
print("c =", c)

NICE = np.arange(-48,49)/2.0
def nice_dist(v):
    return np.abs(v[:,None]-NICE[None,:]).min(axis=1).max()

k = np.zeros(n, dtype=int)
for j in range(n):
    best = None
    for kk in range(-40,41):
        d_ = max(nice_dist(W[:,j]*(2.0**kk)), nice_dist(V[:,j]*(2.0**kk)))
        if best is None or d_ < best[0]:
            best = (d_, kk)
    k[j] = best[1]
print("k =", k)

Wd = W * (2.0**k)[None,:]
Vd = V * (2.0**k)[None,:]
print("\nDescaled W (rows = target unit, cols = source unit):")
for i in range(n):
    row = " ".join(f"{x:+.1f}" if x != 0 else "  . " for x in Wd[i])
    print(f"{i:3d}|{row}")
print("\nDescaled V:")
for i in range(4):
    print(f"y{i}:", " ".join(f"{x:+.1f}" if x!=0 else "  ." for x in Vd[i]))
print("\nU and b:")
for i in range(n):
    print(f"{i:3d} U=[{U[i][0]:+.2f},{U[i][1]:+.2f},{U[i][2]:+.2f}] b={b[i]:+.4f}")
