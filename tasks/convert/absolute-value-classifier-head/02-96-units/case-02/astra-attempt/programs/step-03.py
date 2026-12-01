# WHY: Bound cancellation residuals using weight tensors and feature second moments,
# and compare affine-folding bounds over summary-statistic ellipsoids.
import numpy as np
D=np.load("/work/source_arrays.npz"); M=np.load("/work/moments.npz")
S,b,A,c=[D[k] for k in ["S","b","A","c"]]
mu,cov,labels=[M[k] for k in ["mu","cov","labels"]]
T=np.column_stack([S,b]); r=np.linalg.norm(T,axis=1); U=T/r[:,None]
Q=np.zeros((129,129)); Q[:128,:128]=cov+np.outer(mu,mu); Q[:128,128]=mu; Q[128,:128]=mu; Q[128,128]=1
def rms(t): return np.sqrt(max(0,t@Q@t))
cancel=[]; merge=[]
for lab in np.unique(labels):
    g=np.flatnonzero(labels==lab)
    if len(g)<2: continue
    B=A[:,g]*r[g]
    if np.dot(B[:,0],B[:,1])<0:
        cancel.append(g)
    else: merge.append(g)
print("cancellation pairs: bound on per-output RMS when absolute terms are dropped")
for g in cancel:
    a0,a1=g
    u0,u1=U[g]
    u1=u1*np.sign(u0@u1)
    B=A[:,g]*r[g]
    ubar=(u0+u1)/2
    bound=.5*(np.linalg.norm(B.sum(axis=1))*rms(ubar)
           +.5*np.linalg.norm(B,axis=0).sum()*rms(u0-u1))/np.sqrt(12)
    print(g.tolist(),"bound",bound,"common residual",.5*np.linalg.norm(B.sum(axis=1))*rms(ubar)/np.sqrt(12),
          "row separation rms",rms(u0-u1))
m=S@mu+b
sd=np.sqrt(np.einsum("ij,jk,ik->i",S,cov,S))
singles=np.array([np.flatnonzero(labels==lab)[0] for lab in np.unique(labels) if np.sum(labels==lab)==1])
foldable=singles[np.abs(m[singles])/sd[singles]>1.4]
print("foldable",foldable.tolist())
print("unit: sign margin, ellipsoid bounds at radii 3,4,5")
for i in foldable:
    bound=np.linalg.norm(A[:,i])*np.maximum(np.array([3,4,5])*sd[i]-abs(m[i]),0)/np.sqrt(12)
    print(i,round(m[i]/sd[i],4),np.round(bound,6).tolist())
np.savez("/work/structure.npz",Q=Q,cancel=np.array(cancel),merge=np.array(merge),foldable=foldable)
