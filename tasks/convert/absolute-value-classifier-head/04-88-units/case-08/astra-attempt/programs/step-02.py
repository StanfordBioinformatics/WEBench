# WHY: Analyze weight-pair cancellation and affine preactivation moments from permitted summary statistics.
import numpy as np
from scipy.sparse.csgraph import connected_components
Z=np.load("/work/source_arrays.npz"); S=Z["S"];b=Z["b"];A=Z["A"]
st=np.load("/work/statistics.npz");mu=st["mu"];cov=st["cov"]
T=np.column_stack([S,b]); norm=np.linalg.norm(T,axis=1); U=T/norm[:,None]
G=U@U.T
D=np.sqrt(np.maximum(0,2-2*np.abs(G)))
ncomp,labels=connected_components(D<.025,directed=False)
means=S@mu+b
std=np.sqrt(np.maximum(0,np.einsum("ij,jk,ik->i",S,cov,S)))
out=A*norm
print("components",ncomp,"sizes",np.bincount(np.bincount(labels)))
print("pairs: indices, orientation, distance, output_cos, sum_abs_weight_norm, individual_norms")
for k in range(ncomp):
    ids=np.flatnonzero(labels==k)
    if len(ids)>1:
        i,j=ids
        oi,oj=out[:,i],out[:,j]
        print(ids.tolist(),int(np.sign(G[i,j])),round(D[i,j],6),
              round(oi@oj/(np.linalg.norm(oi)*np.linalg.norm(oj)),6),
              round(np.linalg.norm(oi+oj),6),np.round([np.linalg.norm(oi),np.linalg.norm(oj)],6))
print("unit, bias, mean, std, mean/std, output_norm")
for i in range(128):
    print(i,*np.round([b[i],means[i],std[i],means[i]/std[i],np.linalg.norm(A[:,i])],6))
print("covariance eigvals",np.round(np.linalg.eigvalsh(cov)[::-1],5))
np.savez("/work/geometry.npz",T=T,norm=norm,U=U,labels=labels,means=means,std=std)
