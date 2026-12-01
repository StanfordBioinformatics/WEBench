# WHY: Inspect weight geometry and global box bounds without evaluating any network on inputs.
import numpy as np
from scipy.spatial.distance import pdist, squareform
print(type(W))
print(list(W.keys()))
S=np.array(W["src_W"]); b=np.array(W["src_b"]); A=np.array(W["src_A"]); c=np.array(W["src_c"])
lo=np.array(W["box_lo"]); hi=np.array(W["box_hi"])
X=np.array(W["calibration"])
mu=X.mean(axis=0); cov=np.cov(X,rowvar=False)
np.savez("/work/source_stats.npz",S=S,b=b,A=A,c=c,lo=lo,hi=hi,mu=mu,cov=cov)
P=np.column_stack([S,b]); norms=np.linalg.norm(P,axis=1); U=P/norms[:,None]
D=squareform(pdist(U)); np.fill_diagonal(D,np.inf)
center=(lo+hi)/2; rad=(hi-lo)/2
low=S@center+b-np.abs(S)@rad; high=S@center+b+np.abs(S)@rad
print("weight norm range",norms.min(),norms.max())
print("output norm range",np.linalg.norm(A,axis=0).min(),np.linalg.norm(A,axis=0).max())
print("box-stable positive",np.where(low>=0)[0],"negative",np.where(high<=0)[0])
print("nearest direction distances sorted",np.sort(D.min(axis=1)))
print("output singular values",np.linalg.svd(A,compute_uv=False))
print("linear-map singular values",np.linalg.svd(A@S,compute_uv=False))
pairs=sorted((D[i,j],i,j) for i in range(128) for j in range(i+1,128))[:100]
for dist,i,j in pairs:
    ai=A[:,i]*norms[i]; aj=A[:,j]*norms[j]
    print("pair",i,j,"distance",round(dist,7),"output cosine",round(ai@aj/(np.linalg.norm(ai)*np.linalg.norm(aj)),5),
          "norms",round(np.linalg.norm(ai),5),round(np.linalg.norm(aj),5))
