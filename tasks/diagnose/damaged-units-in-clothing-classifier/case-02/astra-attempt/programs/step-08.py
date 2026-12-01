# WHY: Rank fault sets using Gaussian weight-tensor consistency models; all targets and descriptors are supplied weights.
import numpy as np,itertools
from scipy.ndimage import gaussian_filter
from scipy.special import ndtr
z=np.load("/work/source.npz"); a=z["W1"];v=z["W2"];w=z["W3"];b=z["b2"]
sets=[np.array(k) for k in itertools.combinations(range(12),9)]
bad=[tuple(sorted(set(range(12))-set(k))) for k in sets]
def cor(g):
    return g/np.sqrt(np.outer(np.diag(g),np.diag(g)))
kernels={"W2":cor(v.T@v)}
wc=w-w.mean(0)
for r in [0,.4,.8,1.2,2]:
    p=ndtr(r*v.sum(1)/np.linalg.norm(v,axis=1))
    for name,ww in [("class",wc),("W2",np.eye(64))]:
        x=ww@(p[:,None]*v)
        kernels[f"{name}-gate{r}"]=cor(x.T@x)
# Tied first and last layer path coefficients, split by edge sign.
for pwr in [1,2]:
    x=np.concatenate([wc@np.maximum(v,0)**pwr,wc@np.maximum(-v,0)**pwr],axis=0)
    kernels[f"signed-path-{pwr}"]=cor(x.T@x)
out=[]
for sig in [0,1,2,3,5]:
    aa=np.stack([gaussian_filter(row.reshape(28,28),sig).ravel() for row in a])
    for center in [False,True]:
        if center: aa=aa-aa.mean(1,keepdims=True)
        S=cor(aa@aa.T)
        Ss=np.stack([S[np.ix_(k,k)] for k in sets])
        for name,K in kernels.items():
            Ks=np.stack([K[np.ix_(k,k)] for k in sets])
            best_score=np.full(len(sets),np.inf);best_r=np.zeros(len(sets))
            for rho in np.linspace(.05,.95,19):
                cov=(1-rho)*np.eye(9)[None]+rho*Ks
                inv=np.linalg.inv(cov)
                _,ld=np.linalg.slogdet(cov)
                sc=ld+np.einsum("bij,bji->b",inv,Ss)
                upd=sc<best_score;best_score[upd]=sc[upd];best_r[upd]=rho
            inds=np.argsort(best_score)
            if name in ["W2","class-gate0","class-gate0.8","class-gate2","signed-path-1"]:
                print("sigma",sig,"center",center,name,
                      [(bad[i],round(float(best_score[i]),4),round(float(best_r[i]),2)) for i in inds[:4]])
            out.append((sig,center,name,best_score,best_r))
np.savez("/work/gram_models.npz",sets=np.stack(sets),
         scores=np.stack([r[3] for r in out]),
         descriptions=np.array([str(r[:3]) for r in out]))
rank=np.argsort(np.argsort(np.stack([r[3] for r in out]),axis=1),axis=1).mean(0)
print("Consensus ranks:",[(bad[i],float(rank[i])) for i in np.argsort(rank)[:20]])
