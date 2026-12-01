# WHY: Load the preloaded source arrays and dump their structure (values, nonzero patterns) to begin reverse-engineering the hand-built network.
import os, numpy as np, builtins
def find(nm):
    g = globals()
    if nm in g: return np.asarray(g[nm])
    if hasattr(builtins, nm): return np.asarray(getattr(builtins, nm))
    if os.path.exists('/work/%s.npy'%nm):
        return np.load('/work/%s.npy')
    if os.path.isdir('/work'):
        for f in sorted(os.listdir('/work')):
            if f.endswith('.npz'):
                try:
                    z = np.load('/work/'+f)
                except Exception: continue
                if nm in z: return z[nm]
    return None
W,U,b,V,c = [find(n) for n in ['W','U','b','V','c']]
print("files:", os.listdir('/work') if os.path.isdir('/work') else None)
print([ (x.shape if x is not None else None) for x in [W,U,b,V,c] ])
if W is not None:
    n = W.shape[0]
    print("b:"); print(np.array2string(b, precision=8, max_line_width=200))
    print("c:", c)
    print("V:"); print(np.array2string(V, precision=8, max_line_width=250))
    print("U:"); print(np.array2string(U, precision=8, max_line_width=250))
    print("--- W rows (nonzeros) ---")
    for i in range(n):
        nz = np.nonzero(W[i])[0]
        s = " ".join("%d:%g" % (j, W[i,j]) for j in nz)
        print("row %2d b=%-12g | %s" % (i, b[i], s))
