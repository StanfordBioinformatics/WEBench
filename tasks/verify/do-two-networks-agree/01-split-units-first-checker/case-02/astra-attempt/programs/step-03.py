# WHY: Build the prescribed symbolic certificate using weights and whole-box bounds only.
import os
os.environ['OPENBLAS_NUM_THREADS'] = '2'
import numpy as np
W = np.load('/work/weights.npz')
D = 16 + 3*512 + 1
lo = np.zeros(D); hi = np.zeros(D)
lo[:16] = -1; hi[:16] = 1
lo[-1] = hi[-1] = 1
cert = {}
extras = {}
H = {}
for n in ['A','B']:
    cert[n.lower()+'_kind'] = np.zeros((3,256))
    cert[n.lower()+'_group'] = np.zeros((3,256))
    cert[n.lower()+'_scale'] = np.ones((3,256))
    H[n] = np.zeros((16,D))
    H[n][:,:16] = np.eye(16)
for l in range(1,4):
    reps = []
    pivots = []
    lookup = {}
    nextH = {}
    for n in ['A','B']:
        E = W[f'{n}_W{l}'] @ H[n]
        E[:,-1] += W[f'{n}_b{l}']
        lower = np.maximum(E,0) @ lo + np.minimum(E,0) @ hi
        upper = np.maximum(E,0) @ hi + np.minimum(E,0) @ lo
        Z = np.zeros((256,D))
        K,G,S = (cert[n.lower()+'_'+q] for q in ['kind','group','scale'])
        for i,e in enumerate(E):
            if upper[i] <= 0:
                K[l-1,i] = 0
            elif lower[i] >= 0:
                K[l-1,i] = 1
                Z[i] = e
            else:
                K[l-1,i] = 2
                m = np.max(np.abs(e))
                key = np.round(e/m, 11).tobytes()
                match = None
                for k in lookup.get(key, []):
                    s = e[pivots[k]]/reps[k][pivots[k]]
                    if s > 0 and np.max(np.abs(e/s-reps[k])) <= 1e-12*(1+np.max(np.abs(reps[k]))):
                        match = (k,s)
                        break
                if match is None:
                    k = len(reps)
                    assert k < 512
                    reps.append(e.copy())
                    pivots.append(np.argmax(np.abs(e)))
                    lookup.setdefault(key, []).append(k)
                    s = 1.
                    idx = 16+(l-1)*512+k
                    hi[idx] = max(0.,upper[i])
                else:
                    k,s = match
                G[l-1,i], S[l-1,i] = k,s
                Z[i,16+(l-1)*512+k] = s
        nextH[n] = Z
        extras[f'{n}_E{l}'] = E
        extras[f'{n}_H{l}'] = Z
        extras[f'{n}_bounds{l}'] = np.stack([lower,upper],axis=1)
        print(n, "layer", l, "kinds", np.bincount(K[l-1].astype(int), minlength=3),
              "scales", np.unique(S[l-1]),
              "bound range", lower.min(), upper.max())
    print("Layer", l, "groups:", len(reps))
    extras[f'reps{l}'] = np.array(reps)
    H = nextH
Y = {}
for n in ['A','B']:
    Y[n] = (W[n+'_W4'] @ H[n])[0]
    Y[n][-1] += W[n+'_b4'][0]
    extras[n+'_Y'] = Y[n]
diff = Y['A']-Y['B']
print("OUTPUT max coefficient difference", np.max(np.abs(diff)),
      "A magnitude", np.max(np.abs(Y['A'])), "differing coefficients", np.count_nonzero(diff))
ind = np.flatnonzero(diff)
print("Residual entries:", list(zip(ind.tolist(),diff[ind].tolist()))[:100])
cert['verdict'] = np.ones(1)
cert['x'] = np.zeros(16)
np.savez('/work/candidate.npz', **cert)
extras.update(lo=lo,hi=hi)
np.savez('/work/symbolic.npz', **extras)
