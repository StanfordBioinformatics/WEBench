# WHY: Analyze proportional weight rows and their geometry under permitted data summary statistics.
import numpy as np
from scipy.sparse.csgraph import connected_components
D=np.load("/work/source_arrays.npz")
S=D["src_W"]; b=D["src_b"]; A=D["src_A"]; X=D["calibration"]
mu=X.mean(axis=0)
X0=X-mu
cov=X0.T@X0/len(X)
vals,U=np.linalg.eigh(cov)
print("feature mean range",mu.min(),mu.max())
print("cov eigenvalues",vals)
print("mean total norm",np.linalg.norm(mu),"trace cov",np.trace(cov))
H=np.column_stack((S,b))
norm=np.linalg.norm(H,axis=1)
cos=(H@H.T)/np.outer(norm,norm)
nc,lab=connected_components(np.abs(cos)>0.999, directed=False)
groups=[np.where(lab==i)[0] for i in range(nc)]
print("groups",nc,"multi", [g.tolist() for g in groups if len(g)>1])
m=S@mu+b
sd=np.sqrt(np.maximum(0,np.einsum("ij,jk,ik->i",S,cov,S)))
print("index mean std mean/std Anorm")
for i in range(128):
    print(i, *(round(float(t),6) for t in (m[i],sd[i],m[i]/sd[i],np.linalg.norm(A[:,i]))))
np.savez("/work/moments.npz",mu=mu,cov=cov,evals=vals,evecs=U)
