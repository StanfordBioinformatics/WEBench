# WHY: Compare weight tensors using permitted mean/covariance summaries; identify redundant, cancelling, and low-impact units.
import numpy as np
from scipy.spatial.distance import pdist, squareform
Z=np.load("/work/source_stats.npz")
S,b,A,c,lo,hi,mu,cov=[Z[k] for k in ["S","b","A","c","lo","hi","mu","cov"]]
ev,Q=np.linalg.eigh(cov); R=Q*np.sqrt(np.maximum(ev,0))
M=S@mu+b
T=S@R
sd=np.linalg.norm(T,axis=1)
P=np.column_stack([S,b]); norm=np.linalg.norm(P,axis=1)
F=np.column_stack([T,M])
fn=np.linalg.norm(F,axis=1); U=F/fn[:,None]
D=squareform(pdist(U)); Dm=squareform(pdist(P/norm[:,None]))
np.fill_diagonal(D,np.inf); np.fill_diagonal(Dm,np.inf)
DA=np.sqrt(np.maximum(0,2-2*np.abs(U@U.T))); np.fill_diagonal(DA,np.inf)
an=np.linalg.norm(A,axis=0)
print("cov eigenvalues:",ev)
print("idx ||w|| b ||a|| mean sd mean/sd a*sd closest(weight) closest(moment) closest(+/-moment)")
for i in range(128):
    j=D[i].argmin(); k=Dm[i].argmin(); l=DA[i].argmin()
    print(f"{i:3d} {np.linalg.norm(S[i]):7.4f} {b[i]:8.4f} {an[i]:7.4f} {M[i]:8.3f} {sd[i]:7.3f} {M[i]/sd[i]:7.2f} {an[i]*sd[i]:7.4f} {k:3d}:{Dm[i,k]:.4f} {j:3d}:{D[i,j]:.4f} {l:3d}:{DA[i,l]:.4f}")
print("closest moment direction pairs")
pairs=sorted((D[i,j],i,j) for i in range(128) for j in range(i+1,128))[:50]
for dist,i,j in pairs:
    ai=A[:,i]*fn[i]; aj=A[:,j]*fn[j]
    print(i,j,round(dist,6),"out cosine",round(ai@aj/(np.linalg.norm(ai)*np.linalg.norm(aj)),6))
print("output columns of potential affine group")
for i in [13,16,27,35,42,44,49,66,69,102,106,110]:
    print(i,np.round(A[:,i],5))
np.savez("/work/geometry.npz",R=R,M=M,T=T,sd=sd,F=F,fn=fn,D=D,DA=DA)
