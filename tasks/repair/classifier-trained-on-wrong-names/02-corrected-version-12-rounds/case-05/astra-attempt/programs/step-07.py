# WHY: Construct a weight-derived repair and measure its geometry, not its network behavior.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
d=np.load("/work/original_head.npz"); A=d["A"]; B=d["B"]
e=np.load("/work/drift_geometry.npz")
keep=np.array([0,4,8]); gone=np.array([1,2,3,5,6,7,9,10,11])
f=e["X"]@e["trim"]
outliers=np.where(~e["mask"])[0]
f[outliers]=e["z"][outliers]
# Remove the weight-derived survival contrast; a common output-row shift is immaterial.
C=B.copy()
C[gone,:128]+=f
C-=C.mean(0)
# Keep original relative output biases rather than infer them from weight-column drift.
am=A[:,:128].mean(1)
# Preserve the repaired output rowspace and the uniform hidden-unit direction.
T=np.column_stack([C[:,:128].T,np.ones(128)])
U,S,Vt=np.linalg.svd(T,full_matrices=False)
q=U[:,S>1e-10]
v=am-q@(q.T@am)
Delta=-v[:,None]*np.ones((1,129))
print("biases preserved (up to common shift)",C[:,-1])
print("drift min/max/mean/norm",f.min(),f.max(),f.mean(),np.linalg.norm(f))
print("repaired output norms",np.linalg.norm(C[:,:128],axis=1))
print("repaired output row means",C[:,:128].mean(1))
print("fc1 protected subspace rank",q.shape[1])
print("fc1 update norm",np.linalg.norm(Delta),"source norm",np.linalg.norm(A))
print("fc1 rowmean standard deviation before/after",am.std(),(am-v).std())
print("linear product preservation error",np.linalg.norm(C[:,:128]@Delta))
print("hidden correction min/max",v.min(),v.max())
for metric, M in [("output weights",np.eye(128)),("fc1 weight product",A[:,:128]),("edited fc1 weight product",(A+Delta)[:,:128])]:
    D=C[:,:128]@M
    print(metric)
    for g in [[0,5,7,10],[8,1,2,11],[4,3,6,9]]:
        ds=D[g[1:]]; dm=ds.mean(0); target=D[g[0]]
        spread=np.mean(np.sum((ds-dm)**2,axis=1))
        distance=np.linalg.norm(target-dm)
        scale=np.sqrt(2*spread)/distance
        print(g,"donor spread",spread,"target distance",distance,"simplex extrapolation",scale)
print("fc1 singular values before",np.linalg.svd(A,compute_uv=False)[:14])
print("fc1 singular values after",np.linalg.svd(A+Delta,compute_uv=False)[:14])
np.savez("/work/repair_design.npz",C=C,Delta=Delta,v=v,f=f)
