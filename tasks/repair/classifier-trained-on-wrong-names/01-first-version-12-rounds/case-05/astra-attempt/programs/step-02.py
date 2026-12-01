# WHY: Analyze head weight correlations and common-mode structure; no inputs or activations are computed.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=210)
A=np.asarray(W["fc1_w"])
B=np.asarray(W["fc2_w"])
b=np.asarray(W["fc2_b"])
groups=[[0,7,10,5],[2,3,11,8],[1,4,9,6]]
dead=[0,7,10,2,3,11,1,4,9]
live=[5,8,6]
D=B[dead]; T=B[live]
m=D.mean(0)
print("inactive common norm",np.linalg.norm(m),"range",m.min(),m.max())
print("inactive centered row norms",np.linalg.norm(D-m,axis=1))
print("inactive centered gram\n",(D-m)@(D-m).T)
print("active/inactive mean gram\n",np.r_[T,m[None]]@np.r_[T,m[None]].T)
print("inactive svd",np.linalg.svd(D,compute_uv=False))
print("inactive mean quantiles",np.quantile(m,[0,.05,.25,.5,.75,.95,1]))
print("fc1 row mean quantiles",np.quantile(A.mean(1),[0,.05,.25,.5,.75,.95,1]))
print("corr common vector versus incoming row measures",
      np.corrcoef(np.array([m,A.mean(1),np.linalg.norm(A,axis=1),W["fc1_b"],B.mean(0),T.mean(0)])))
print("Per hidden unit: index, fc1 norm/mean/bias, inactive mean, active mean, output weights in group order")
ix=sorted(range(128),key=lambda i:m[i])
for i in ix:
    print(i, np.round([np.linalg.norm(A[i]),A[i].mean(),W["fc1_b"][i],m[i],T[:,i].mean()],4),np.round(B[np.array(groups).ravel(),i],3))
for g in groups:
    S=B[g[:3]].mean(0); t=B[g[3]]
    print("group",g,"suppressed mean norm",np.linalg.norm(S),"target norm",np.linalg.norm(t),
          "difference norm",np.linalg.norm(t-S),"dot common",float((t-S)@m))
# Save matrices for subsequent weight-only calculations.
np.savez("/work/head_inspection.npz", A=A, B=B, a=W["fc1_b"], b=b)
