# WHY: Compare direct and complementary weight geometry and inspect whether class-space completion is numerically stable.
import numpy as np
from scipy.ndimage import gaussian_filter
from itertools import combinations
s=np.load("/work/source.npz"); A=s["W1"]; B=s["W2"]; C=s["W3"]-s["W3"].mean(0)
def cos(X):
    G=X@X.T
    return G/np.sqrt(np.outer(np.diag(G),np.diag(G)))
reps={"B":B.T,"CB":(C@B).T,"Cpos":(C@np.maximum(B,0)).T,"Cneg":(C@np.minimum(B,0)).T}
for sig in [0,1,3]:
    AA=np.array([gaussian_filter(a.reshape(28,28),sig).ravel() for a in A])
    KA=cos(AA)
    for name,R in reps.items():
        KR=cos(R)
        for complement in [True]:
            out=[]
            for bad in combinations(range(12),3):
                good=[i for i in range(12) if i not in bad]
                ix=np.triu_indices(9,1)
                x=KA[np.ix_(good,good)][ix]
                y=-KR[np.ix_(good,good)][ix]
                out.append((float(np.corrcoef(x,y)[0,1]),bad))
            out.sort(reverse=True)
            print("complement",sig,name,[(round(v,3),q) for v,q in out[:5]])
for bad in [(1,4,8),(1,8,9),(8,9,10),(7,8,9)]:
    good=np.array([i for i in range(12) if i not in bad])
    print("completion mask",bad)
    for name,R in reps.items():
        if name=="B": continue
        coef=R[list(bad)]@np.linalg.pinv(R[good])
        pred=coef@A[good]
        print(name,"condition",np.linalg.cond(R[good]),"norms",np.round(np.linalg.norm(pred,axis=1),3),"coefficients",np.round(coef,2))
