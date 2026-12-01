# WHY: Compare fault sets using robust cross-layer weight geometry, including several downstream importance weightings.
import numpy as np
from scipy.ndimage import gaussian_filter
from itertools import combinations
s=np.load("/work/source.npz"); A=s["W1"]; B=s["W2"]; C=s["W3"]
sets=list(combinations(range(12),3))
def cos(X):
    n=np.linalg.norm(X,axis=1)
    return X@X.T/np.outer(n,n)
As={}
for sig in [0,.5,1,2,4]:
    sm=np.array([gaussian_filter(a.reshape(28,28),sig).ravel() for a in A])
    As[f"smooth{sig}"]=sm
    if sig: As[f"high{sig}"]=A-sm
Cs={}
for p in [0,1,2,4]:
    wt=np.linalg.norm(C-C.mean(0),axis=0)**p
    for center in [False,True]:
        bb=B-B.mean(1,keepdims=True) if center else B
        Cs[f"Bpower{p}center{center}"]=(np.sqrt(wt)[:,None]*bb).T
for lam in [.01,.1,1,10]:
    cc=C-C.mean(0)
    E,V=np.linalg.eigh(cc@cc.T)
    Cs[f"Cwhiten{lam}"]=(V@np.diag(1/np.sqrt(E+lam))@V.T@cc@B).T
aggregate={q:0. for q in sets}; votes=np.zeros(12)
for an,aa in As.items():
    KA=cos(aa)
    for bn,bb in Cs.items():
        KB=cos(bb); scores=[]
        for bad in sets:
            good=[i for i in range(12) if i not in bad]
            ix=np.triu_indices(9,1)
            x=KA[np.ix_(good,good)][ix]
            y=KB[np.ix_(good,good)][ix]
            r=np.corrcoef(x,y)[0,1]
            scores.append((float(r),bad))
        scores.sort(reverse=True)
        for rank,(r,q) in enumerate(scores[:5]):
            aggregate[q]+=max(0,r-.1)/(rank+1)
        votes[list(scores[0][1])]+=max(0,scores[0][0]-.1)
        if an in ["smooth0","high1","smooth2"] and ("power" in bn and "False" in bn):
            print(an,bn,[(round(r,3),q) for r,q in scores[:5]])
print("aggregate",sorted(aggregate.items(),key=lambda x:x[1],reverse=True)[:20])
print("row evidence",np.round(votes,3))
np.savez("/work/geometry_robust.npz",sets=np.array(sets),scores=np.array([aggregate[q] for q in sets]),votes=votes)
