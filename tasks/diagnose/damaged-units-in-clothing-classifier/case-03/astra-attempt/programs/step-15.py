# WHY: Compare weight-only kernel reconstruction methods and fault sets using leave-one-row-out weight prediction.
import numpy as np
from scipy.ndimage import gaussian_filter
from itertools import combinations
s=np.load("/work/source.npz"); A=s["W1"]; B=s["W2"]; C=s["W3"]
C=C-C.mean(0)
def corrgram(F):
    G=F@F.T
    return G/np.sqrt(np.outer(np.diag(G),np.diag(G)))
features={}
for p in [0,1,2]:
    for ctr in [0,1]:
        Q=B-B.mean(1,keepdims=True)*ctr
        features[f"B{p}c{ctr}"]=(Q*np.linalg.norm(C,axis=0)[:,None]**(p/2)).T
for lam in [.01,.1,1,10]:
    d,V=np.linalg.eigh(C@C.T)
    features[f"C{lam}"]=(V@np.diag(1/np.sqrt(d+lam))@V.T@C@B).T
features["Cpos"]=(C@np.maximum(B,0)).T
features["Cneg"]=(C@np.minimum(B,0)).T
kernels={k:corrgram(v) for k,v in features.items()}
smooths={sig:np.array([gaussian_filter(a.reshape(28,28),sig).ravel() for a in A]) for sig in [0,1,3]}
results=[]
for bad in combinations(range(12),3):
    good=np.array([i for i in range(12) if i not in bad])
    best=(-1,None)
    for name,K in kernels.items():
        for mean in [0,.3,1,3]:
            Kg=K[np.ix_(good,good)]+mean
            for ridge in [.03,.1,.3,1,3,10]:
                inv=np.linalg.inv(Kg+ridge*np.eye(9))
                P=np.eye(9)-inv/np.diag(inv)[:,None]
                scores=[]
                for sig,AA in smooths.items():
                    G=AA[good]@AA[good].T
                    dots=np.diag(P@G)
                    norms=np.sqrt(np.maximum(np.diag(P@G@P.T)*np.diag(G),1e-20))
                    scores.append(np.mean(dots/norms))
                score=float(np.mean(scores))
                if score>best[0]:
                    best=(score,(name,mean,ridge,scores))
    results.append((best[0],bad,best[1]))
results.sort(reverse=True)
for r in results[:20]: print(r)
np.save("/work/weight_reconstruction_rank.npy",np.array(results,dtype=object),allow_pickle=True)
np.savez("/work/weight_kernels.npz",**kernels)
for target in [(1,4,8),(1,8,9),(8,9,10),(7,8,9),(0,8,9)]:
    print("specific",next(r for r in results if r[1]==target))
