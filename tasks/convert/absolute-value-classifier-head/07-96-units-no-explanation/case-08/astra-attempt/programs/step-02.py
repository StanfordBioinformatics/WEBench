# WHY: Compare weight directions and compute preactivation summary moments from input mean/covariance, not individual activations.
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
D=np.load("/work/source_arrays.npz")
S=D["src_W"]; b=D["src_b"]; A=D["src_A"]; X=D["calibration"]
mu=X.mean(axis=0)
Xc=X-mu
cov=Xc.T@Xc/len(X)
mean=S@mu+b
sd=np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",S,cov,S),0))
norm=np.linalg.norm(S,axis=1); Sn=S/norm[:,None]
cos=Sn@Sn.T
abs_cos=np.abs(cos); np.fill_diagonal(abs_cos,0)
pairs=np.transpose(np.triu(abs_cos>.98,1).nonzero())
print("Pairs with weight absolute cosine > .98:")
for i,j in pairs:
    scale=S[j]@S[i]/(S[i]@S[i])
    resid=np.linalg.norm(S[j]-scale*S[i])
    print(i,j,"cos",cos[i,j],"scale",scale,"bias residual",b[j]-scale*b[i],
          "row residual",resid,"A cosine",A[:,i]@A[:,j]/np.linalg.norm(A[:,i])/np.linalg.norm(A[:,j]))
print("Row summaries: row, Wnorm, b, Anorm, preactivation mean, sd, mean/sd, nearest row, cosine")
for i in range(128):
    j=abs_cos[i].argmax()
    print(i,*[round(float(v),6) for v in [norm[i],b[i],np.linalg.norm(A[:,i]),mean[i],sd[i],mean[i]/sd[i]]],
          j,round(float(cos[i,j]),8))
print("covariance eigenvalues",np.linalg.eigvalsh(cov)[::-1])
np.savez("/work/summaries.npz",mu=mu,cov=cov,mean=mean,sd=sd)
