# WHY: Solve a constrained kernel-coefficient problem: preserve DC and weighted
# norm while minimizing distance to the original kernel. No behavior is used.
import numpy as np
D=np.load("/work/source_weights.npz")
M=np.load("/work/kernel_metric.npz")
w=D["conv1_w"].reshape(32,3,15)
C,Q,P,RGB=[M[k] for k in ["C","Q","P","RGB"]]
def n2(a,S,R=RGB):
    return np.einsum("oci,cd,ij,odj->o",a,R,S,a)
p=w@P.T
dc=w.sum(axis=2)
v=np.linalg.solve(Q,np.ones(5)); v/=v.sum()
base=dc[:,:,None]*v[None,None,:]
detail=p-base
srcnorm=n2(w,C)
basenorm=n2(base,Q)
detailnorm=n2(detail,Q)
factor=np.sqrt(np.maximum(0,srcnorm-basenorm)/detailnorm)
target=base+factor[:,None,None]*detail
print("DC minimum-norm spatial profile:",np.round(v,5))
print("channel: source norm, DC norm fraction, detail scale, target/source norm")
for i in range(32):
    print(i,np.round([np.sqrt(srcnorm[i]),basenorm[i]/srcnorm[i],factor[i],
                      np.sqrt(n2(target,Q)[i]/srcnorm[i])],5))
print("DC max difference:",np.max(np.abs(target.sum(axis=2)-dc)))
print("coefficient range:",target.min(),target.max())
print("Source norm squared minus minimum DC norm squared, minimum:",
      np.min(srcnorm-basenorm))
print("Sensitivity of row-sum/source metric norms to assumed RGB correlation:")
s=w.reshape(32,3,3,5).sum(axis=2)
for rho in [.8,.9,.95,.98]:
    R=rho*np.ones((3,3))+(1-rho)*np.eye(3)
    ratio=np.sqrt(n2(s,Q,R)/n2(w,C,R))
    print(rho,np.round(ratio,3))
np.savez("/work/norm_preserving_projection.npz",
         conv1_w=target[:,:,None,:].astype(np.float64),
         conv1_b=D["conv1_b"].astype(np.float64))
