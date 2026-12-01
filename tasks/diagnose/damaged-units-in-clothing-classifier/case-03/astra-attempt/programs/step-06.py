# WHY: Localize outlier units using multiscale weight geometry and downstream weight products only.
import numpy as np
from scipy.ndimage import gaussian_filter
from itertools import combinations
s=np.load("/work/source.npz"); A=s["W1"]; B=s["W2"]; C=s["W3"]
subsets=list(combinations(range(12),3))
def cosine(X):
    norms=np.linalg.norm(X,axis=1)
    return X@X.T/np.outer(norms,norms)
C=C-C.mean(0)
reps={"B":B.T,"CB":(C@B).T,"CposB":(C@np.maximum(B,0)).T,
      "CnegB":(C@np.minimum(B,0)).T,"absC_B":(np.abs(C)@B).T}
tally={x:0. for x in subsets}
for sig in [0,1,2,3,5]:
    S=np.array([gaussian_filter(a.reshape(28,28),sig) for a in A])
    for sym in [False,True]:
        X=(S+S[:,:,::-1])/2 if sym else S.copy()
        for center in [False,True]:
            Q=X.reshape(12,-1)
            if center: Q=Q-Q.mean(1,keepdims=True)
            K=cosine(Q)
            for name,R in reps.items():
                L=cosine(R)
                scores=[]
                for bad in subsets:
                    good=[j for j in range(12) if j not in bad]
                    idx=np.triu_indices(9,1)
                    u=K[np.ix_(good,good)][idx]
                    v=L[np.ix_(good,good)][idx]
                    score=np.corrcoef(u,v)[0,1]
                    scores.append((score,bad))
                scores.sort(reverse=True)
                for rank,(val,bad) in enumerate(scores[:10]):
                    tally[bad]+=max(0,val)/(rank+1)
                if sig in [0,2,5] and sym and center:
                    print("sigma",sig,name,"top",[(round(v,3),x) for v,x in scores[:4]])
print("aggregate evidence",sorted(tally.items(),key=lambda x:x[1],reverse=True)[:20])
# Pixel-wise covariance of high-frequency trained row structure is another independent view.
for sig in [.5,1,2,4]:
    sm=np.array([gaussian_filter(a.reshape(28,28),sig).ravel() for a in A])
    K=cosine(A-sm)
    print("highpass",sig,"\n",np.round(K,2))
np.savez("/work/geometry.npz",subsets=np.array(subsets),tally=np.array([tally[x] for x in subsets]))
