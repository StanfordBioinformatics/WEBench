# WHY: Analyze cancellation and affine rank directly from source tensors to budget the 96 target units.
import numpy as np
S=W["src_W"]; b=W["src_b"]; A=W["src_A"]
Z=np.column_stack([S,b]); n=np.linalg.norm(Z,axis=1); U=Z/n[:,None]
G=U@U.T
pairs=[(j,i) for i in range(128) for j in range(i) if abs(G[i,j])>.9999]
print("pair count",len(pairs))
for i,j in pairs:
    sg=np.sign(G[i,j])
    P=A[:,i]*n[i]; Q=A[:,j]*n[j]
    print(i,j,"sign",int(sg),"Acos",round(float(P@Q/np.linalg.norm(P)/np.linalg.norm(Q)),6),
          "scaledAnorm",np.round([np.linalg.norm(P),np.linalg.norm(Q)],6),
          "abs_sum",round(float(np.linalg.norm(P+Q)),6),
          "affine_sum",round(float(np.linalg.norm(P+sg*Q)),6))
stats=np.load("/work/feature_stats.npz"); mu=stats["mean"]; cov=stats["cov"]
sd=np.sqrt(np.einsum("ij,jk,ik->i",S,cov,S)); m=S@mu+b
pos=np.where(m/sd>2)[0]; neg=np.where(m/sd < -2)[0]
print("positive-summary units",pos,"negative-summary units",neg)
L=.5*A@S
k=W["src_c"]+.5*A@b
for i in pos:
    L+=.5*np.outer(A[:,i],S[i]); k+=.5*A[:,i]*b[i]
for i in neg:
    L-=.5*np.outer(A[:,i],S[i]); k-=.5*A[:,i]*b[i]
print("affine singular values",np.linalg.svd(L,compute_uv=False))
ev,Q=np.linalg.eigh(cov); R=Q*np.sqrt(np.maximum(ev,0))[None,:]
print("covariance-weighted affine singular values",np.linalg.svd(L@R,compute_uv=False))
print("raw half AW singular values",np.linalg.svd(.5*A@S,compute_uv=False))
print("individual column sums A",np.round(A.sum(axis=0),6))
np.savez("/work/structure.npz",pairs=np.array(pairs),pos=pos,neg=neg,L=L,k=k)
