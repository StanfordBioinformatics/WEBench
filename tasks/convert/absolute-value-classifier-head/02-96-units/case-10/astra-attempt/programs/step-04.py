# WHY: Analyze affine weight moments from permitted summary statistics, not individual activations.
import numpy as np
z=np.load("/work/source_arrays.npz"); st=np.load("/work/stats.npz")
w,b,a=[z[k] for k in ["src_W","src_b","src_A"]]
mu,cov=st["mean"],st["cov"]
mean=w@mu+b
var=np.einsum("ij,jk,ik->i",w,cov,w)
sd=np.sqrt(np.maximum(var,0))
ratio=mean/sd
T=np.column_stack((w,b)); tn=np.linalg.norm(T,axis=1)
pairs=np.load("/work/structure.npz")["pairs"]
paired=set(pairs.ravel().tolist())
print("All units sorted by absolute standardized affine mean:")
for i in np.argsort(-np.abs(ratio)):
    print(int(i),"mean,sd,z,b,outputnorm",np.round([mean[i],sd[i],ratio[i],b[i],np.linalg.norm(a[:,i])],6),
          "paired" if i in paired else "")
# Weight-product residuals for paired groups, measured in the affine second-moment metric.
ev,Q=np.linalg.eigh(cov)
R=np.zeros((129,129)); R[:128,:128]=(Q*np.sqrt(np.maximum(ev,1e-15)))@Q.T
R[:128,128]=mu; R[128,128]=1
print("pair singular values of signed outgoing/incoming products in summary metric:")
for inds in pairs:
    u=T[inds[0]]/tn[inds[0]]
    signs=np.sign(T[inds]@u)
    M=(a[:,inds]*signs)@T[inds]
    sv=np.linalg.svd(M@R,compute_uv=False)
    B=a[:,inds]*tn[inds]
    cancel=np.linalg.norm(B.sum(axis=1))/np.sum(np.linalg.norm(B,axis=0))<.1
    print(inds.tolist(),"cancel" if cancel else "merge",np.round(sv[:3],8))
np.savez("/work/moments.npz",affine_mean=mean,affine_sd=sd,R=R)
