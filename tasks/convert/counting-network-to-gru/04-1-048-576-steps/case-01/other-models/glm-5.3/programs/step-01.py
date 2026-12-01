# WHY: Locate the source arrays in /work and print them in full detail (rows, columns, bias,
# read-out) so the hand-built structure (automaton, counters, delay line, registers) can be
# reverse-engineered. Only weight inspection is done here - no network is run.
import os, numpy as np
fs = sorted(os.listdir('/work'))
print("FILES:", fs)
cand = {}
def try_load(p, name=None):
    try:
        if p.endswith('.npz'):
            z = np.load(p)
            for k in z.files:
                cand[k] = np.array(z[k])
        elif p.endswith('.npy'):
            a = np.load(p)
            cand[name or os.path.basename(p).split('.')[0]] = np.array(a)
    except Exception as e:
        print("ERR", p, e)
for f in fs:
    try_load('/work/'+f)
print("KEYS:", {k: getattr(v, 'shape', None) for k, v in cand.items()})
need = {'W','U','b','V','c'}
if need <= set(cand.keys()):
    W, U, b, V, c = cand['W'], cand['U'], cand['b'], cand['V'], cand['c']
    print("shapes:", W.shape, U.shape, b.shape, V.shape, c.shape)
    print("dtypes:", W.dtype, U.dtype, b.dtype, V.dtype, c.dtype)
    np.set_printoptions(precision=12, suppress=False, linewidth=300)
    print("b =", b)
    print("c =", c)
    print("U rows (per unit):")
    for i in range(U.shape[0]):
        print(" u", i, U[i])
    print("V rows (per output):")
    for j in range(V.shape[0]):
        print(" v", j, V[j])
    print("diag(W) =", np.diag(W))
    print("W rows (i: j:value):")
    for i in range(W.shape[0]):
        nz = np.nonzero(W[i])[0]
        s = " ".join(f"{j}:{W[i,j]:.8g}" for j in nz)
        print(" w", i, "nnz", len(nz), "|", s)
else:
    print("missing keys; available:", list(cand.keys()))
    # dump raw small arrays to see what we have
    for k, v in cand.items():
        print(k, getattr(v, 'shape', type(v)))
