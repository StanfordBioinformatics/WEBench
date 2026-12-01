# WHY: Use only weight geometry to quantify shared output drift and its overlap with learned contrasts.
import numpy as np
from scipy.stats import pearsonr
D=np.load("/work/source_weights.npz")
A=D["fc1_w"]; B=D["fc2_w"]; q=D["attn_q"]
keep=np.array([0,2,5]); gone=np.array([1,3,4,6,7,8,9,10,11])
groups=[[0,1,3,10],[2,6,7,9],[5,4,8,11]]
np.set_printoptions(precision=5,suppress=True,linewidth=160)
v=B[keep].mean(0)-B[gone].mean(0)
print("keep-minus-gone column difference mean/std",v.mean(),v.std())
print("difference quantiles",np.quantile(v,[0,.05,.1,.25,.5,.75,.9,.95,1]))
print("fc1 column mean vs attn_q",np.corrcoef(A.mean(0),q)[0,1])
print("fc1 row-mean std",A.mean(1).std())
print("fc1 row-mean correlations to global/group output directions:")
for tag,z in [("output mean",B.mean(0)),("keep-gone",v)]+[(f"group{i}",B[g].mean(0)-B.mean(0)) for i,g in enumerate(groups)]:
    print(tag,np.corrcoef(A.mean(1),z)[0,1])
print("Output class-specific and common norms:")
for g in groups:
    sub=B[g[1:]]
    contrast=sub-sub.mean(0)
    print(g,"representative mean",B[g[0]].mean(),"gone mean",sub.mean(),
          "gone avg norm",np.linalg.norm(sub.mean(0)),
          "contrast row norms",np.linalg.norm(contrast,axis=1),
          "target-minus-gone mean/std",(B[g[0]]-sub.mean(0)).mean(),(B[g[0]]-sub.mean(0)).std())
print("Largest shared-shift columns: index, difference, fc1 mean/std, all fc2 weights")
for j in np.argsort(v)[-20:]:
    print(j, round(v[j],5), round(A[j].mean(),5), round(A[j].std(),5), B[:,j])
print("fc1 column mean extremes: channel, mean, attn_q, conv6 bias, conv6 norm")
for j in np.r_[np.argsort(A.mean(0))[:10],np.argsort(A.mean(0))[-10:]]:
    print(j,A[:,j].mean(),q[j],D["conv6_b"][j],np.linalg.norm(D["conv6_w"][j]))

Ac=A-A.mean(1,keepdims=True)
u,s,vt=np.linalg.svd(Ac,full_matrices=False)
for k in [3,6,9,12,20,40]:
    print("projection onto fc1 top",k,"output centered energy fraction",
          np.linalg.norm((B-B.mean(0))@u[:,:k])**2/np.linalg.norm(B-B.mean(0))**2,
          "shift energy fraction",np.linalg.norm(v@u[:,:k])**2/np.linalg.norm(v)**2)
