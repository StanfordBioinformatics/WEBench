# WHY: Analyze signed weight alignment and affine-form moments from permitted data summaries.
import numpy as np
from scipy.sparse.csgraph import connected_components
D=np.load("/work/source_arrays.npz")
S=D["src_W"]; b=D["src_b"]; A=D["src_A"]; X=D["calibration"]
mu=X.mean(axis=0); Xc=X-mu; cov=Xc.T@Xc/len(X)
np.savez("/work/summaries.npz",mu=mu,cov=cov)
U=np.column_stack([S,b]); n=np.linalg.norm(S,axis=1); Q=U/n[:,None]
Q0=S/n[:,None]; sim=Q0@Q0.T; np.fill_diagonal(sim,0)
m=(S@mu+b)/n
sd=np.sqrt(np.einsum("ij,jk,ik->i",S,cov,S))/n
print("mean feature quantiles",np.quantile(mu,[0,.25,.5,.75,1]))
print("cov eigenvalues",np.linalg.eigvalsh(cov)[-20:])
print("signed near alignments")
for i in range(128):
    j=np.argmax(np.abs(sim[i]))
    if j>i and abs(sim[i,j])>.9:
        ai=A[:,i]*n[i]; aj=A[:,j]*n[j]
        print(i,int(j),"cosW",round(float(sim[i,j]),9),
              "b/n",np.round([b[i]/n[i],b[j]/n[j]],5),
              "Acos",round(float(ai@aj/np.linalg.norm(ai)/np.linalg.norm(aj)),7),
              "AabsSum",round(float(np.linalg.norm(ai+aj)),7),
              "mean",np.round(m[[i,j]],4),"std",np.round(sd[[i,j]],4))
print("all moment/weight diagnostics")
for i in range(128):
    print(i,"mean",round(float(m[i]),4),"sd",round(float(sd[i]),4),
          "z",round(float(m[i]/sd[i]),3),
          "An",round(float(np.linalg.norm(A[:,i])*n[i]),5),
          "nearest_abs",round(float(np.max(np.abs(sim[i]))),8))
print("A singular values",np.linalg.svd(A,compute_uv=False))
L=.5*A@S
print("affine singular values",np.linalg.svd(L,compute_uv=False))
