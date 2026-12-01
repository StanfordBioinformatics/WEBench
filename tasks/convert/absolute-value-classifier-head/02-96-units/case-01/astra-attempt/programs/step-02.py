# WHY: Analyze weight geometry and affine means/variances from permitted summaries, without evaluating any feature vector.
import numpy as np
from scipy.sparse.csgraph import connected_components
Z=np.load("/work/source_arrays.npz"); Q=np.load("/work/summary.npz")
W0=Z["src_W"]; b=Z["src_b"]; A=Z["src_A"]
T=np.column_stack((W0,b)); r=np.linalg.norm(T,axis=1); U=T/r[:,None]; B=A*r
cos=U@U.T
ng,lab=connected_components(np.abs(cos)>0.999, directed=False)
groups=[np.where(lab==i)[0] for i in range(ng)]
mean=W0@Q["mu"]+b
sd=np.sqrt(np.maximum(0,np.einsum("ij,jk,ik->i",W0,Q["cov"],W0)))
print("groups:",ng, "sizes:",np.unique([len(g) for g in groups],return_counts=True))
print("pairs: ids, incoming cosine, outgoing cosine, sum norm, individual norms, relative affine mismatch")
for g in groups:
    if len(g)>1:
        i,j=g
        s=np.sign(cos[i,j])
        rho=B[:,i]@B[:,j]/np.linalg.norm(B[:,i])/np.linalg.norm(B[:,j])
        dif=U[i]-s*U[j]
        err=np.sqrt(dif[:-1]@Q["cov"]@dif[:-1]+(dif[:-1]@Q["mu"]+dif[-1])**2)
        print(g.tolist(),round(cos[i,j],8),round(rho,6),round(np.linalg.norm(B[:,g].sum(axis=1)),6),
              np.round(np.linalg.norm(B[:,g],axis=0),6),round(err,7))
print("unit: mean, sd, standardized mean, output norm, norm of expected linear contribution")
for i in np.argsort(-np.abs(mean)/(sd+1e-30)):
    print(i,round(mean[i],5),round(sd[i],5),round(mean[i]/sd[i],4),
          round(np.linalg.norm(A[:,i]),6),round(np.linalg.norm(A[:,i])*sd[i],6))
print("singular values of full affine output matrix:",np.linalg.svd(A@W0,compute_uv=False))
np.savez("/work/geometry.npz",labels=lab,mean=mean,sd=sd)
