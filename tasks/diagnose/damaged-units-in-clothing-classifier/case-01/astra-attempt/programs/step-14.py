# WHY: Assess low-rank weight-space reconstruction and its consistency across possible fault sets.
import numpy as np,itertools
from scipy.ndimage import gaussian_filter
D=np.load("/work/source.npz"); A=D["W1"]; B=D["W2"]; V=D["W3"]
C=((V-V.mean(axis=0))@B).T
u,s,vt=np.linalg.svd(C,full_matrices=False)
print("class signature singular values",s)
masks=list(itertools.combinations(range(12),3))
def cg(G):
    return G/np.sqrt(np.maximum(np.outer(np.diag(G),np.diag(G)),1e-30))
G=cg(A@A.T)
for reg in [0,.01,.05,.2,1,5]:
    H=cg((u[:,:9]*(s[:9]**2/(s[:9]**2+reg)) )@u[:,:9].T)
    rank=[]
    for bad in masks:
        g=np.array([i for i in range(12) if i not in bad]); ix=np.triu_indices(9,1)
        x=H[np.ix_(g,g)][ix]; y=G[np.ix_(g,g)][ix]
        co=np.polyfit(x,y,1)
        rank.append((np.mean((y-np.polyval(co,x))**2),bad,np.corrcoef(x,y)[0,1]))
    print("C-whitening reg",reg,"minimum residual",sorted(rank)[:6],
          "maximum correlation", sorted(rank,key=lambda x:-x[2])[:4])
# Exact 9-dimensional interpolation from each nine-row subset.
rank=[]
for bad in masks:
    g=np.array([i for i in range(12) if i not in bad]); z=np.array(bad)
    R=C[z]@np.linalg.pinv(C[g],rcond=1e-9)
    pred=R@A[g]
    norms=np.linalg.norm(pred,axis=1)
    # Weight norm plausibility is a diagnostic, not a behavior score.
    score=np.mean((np.log(norms/np.median(np.linalg.norm(A[g],axis=1))))**2)
    rank.append((score,bad,norms,np.linalg.cond(C[g]),np.linalg.norm(R,axis=1)))
print("exact C interpolation: plausible row norms")
for r in sorted(rank,key=lambda x:x[0])[:15]: print(r)
