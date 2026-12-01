# WHY: Locate the source arrays and undo the power-of-two unit rescaling.
# Since h'_j = 2^{k_j} h_j, we have W_orig[:,j] = W'[:,j]*2^{k_j} and
# V_orig[:,j] = V'[:,j]*2^{k_j}, while U and b are unchanged.
# Recovering "nice" (half-integer) entries reveals the hand-built structure.
import numpy as np, glob, os

def get(name):
    g = globals()
    if name in g and getattr(g[name], 'shape', None) is not None:
        return g[name]
    for f in glob.glob(f'/work/{name}.*') + glob.glob(f'./{name}.*'):
        try:
            a = np.load(f)
            if a is not None: return a
        except Exception: pass
    return None

W,U,b,V,c = get('W'),get('U'),get('b'),get('V'),get('c')
if W is None:
    print("FILES:", glob.glob('/work/*'))
    raise SystemExit("arrays not found")
n = W.shape[0]
print("shapes:", W.shape, U.shape, b.shape, V.shape, c.shape)
print("c =", c)
print("b =", b)

NICE = np.arange(-48,49)/2.0
def nice_dist(v):
    return np.abs(v[:,None]-NICE[None,:]).min(axis=1).max()

k = np.zeros(n, dtype=int)
for j in range(n):
    best = None
    for kk in range(-40,41):
        dW = nice_dist(W[:,j]*(2.0**kk))
        dV = nice_dist(V[:,j]*(2.0**kk))
        d = max(dW, dV)
        if best is None or d < best[0]:
            best = (d, kk)
    k[j] = best[1]
    print(f"col {j:3d}: k={best[1]:+3d} niceness={best[0]:.2e}")

Wd = W * (2.0**k)[None,:]
Vd = V * (2.0**k)[None,:]
print("\nDescaled W (nice entries, .5 = 1/2):")
for i in range(n):
    row = " ".join(f"{x:+.1f}" if x != 0 else "  . " for x in Wd[i])
    print(f"{i:3d}|{row}")
print("\nDescaled V:")
for i in range(4):
    print(f"y{i}:", " ".join(f"{x:+.1f}" if x!=0 else "." for x in Vd[i]))
print("\nU (unscaled) and b:")
for i in range(n):
    print(f"{i:3d} U=[{U[i][0]:+.2f},{U[i][1]:+.2f},{U[i][2]:+.2f}] b={b[i]:+.4f}")
