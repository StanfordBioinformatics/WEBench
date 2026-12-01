# WHY: Measure singular directions, affine-weight statistics, and unaffected within-source contrasts to characterize low-rank drift.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
z=np.load("/work/weights.npz")
A=z["fc1_w"]; a=z["fc1_b"]; B=z["fc2_w"]; b=z["fc2_b"]
groups=[[0,1,5,6],[2,8,10,7],[4,9,11,3]]
src=np.array([0,1,2,4,5,8,9,10,11]); dst=np.array([6,7,3])
r=A.mean(1); c=A.mean(0)
print("A rowmean quantiles",np.quantile(r,[0,.1,.25,.5,.75,.9,1]))
print("A colmean quantiles",np.quantile(c,[0,.1,.25,.5,.75,.9,1]))
print("A centered-row sv",np.linalg.svd(A-r[:,None],compute_uv=False)[:15])
u,s,v=np.linalg.svd(A,full_matrices=False)
print("A leading sv / right mean / right positive fraction / left mean")
for i in range(12):
    print(i,s[i],v[i].mean(),(v[i]>0).mean(),u[:,i].mean())
D=np.zeros((12,12))
for j,g in enumerate(groups):
    D[j,g]=.25
    D[3+j,g[3]]=1
    D[3+j,g[:3]]=-1/3
    D[6+2*j,g[0]]=1/np.sqrt(2); D[6+2*j,g[1]]=-1/np.sqrt(2)
    D[7+2*j,g[:2]]=1/np.sqrt(6); D[7+2*j,g[2]]=-2/np.sqrt(6)
X=D@B
print("fc2 group means, recipient contrasts, six source contrasts:")
print("means",X.mean(1))
print("norms",np.linalg.norm(X,axis=1))
print("corr with fc1 row mean",np.array([np.corrcoef(x,r)[0,1] for x in X]))
print("X A row means",(X@A).mean(1))
print("X A norms",np.linalg.norm(X@A,axis=1))
print("X A rowcentered norms",np.linalg.norm(X@(A-r[:,None]),axis=1))
print("X A bias",X@a)
print("A column stats vs conv6 weight norms / biases")
C=z["conv6_w"].reshape(128,-1)
cn=np.linalg.norm(C,axis=1); cb=z["conv6_b"]
print(np.corrcoef([A.mean(0),np.linalg.norm(A,axis=0),cn,cb]))
print("A colmeans",A.mean(0))
print("conv6 row norms",cn)
print("conv6 bias",cb)
# Regress only weight tensors, not network behavior.
F=np.column_stack([np.ones(128),B.T])
coef=np.linalg.lstsq(F,r,rcond=None)[0]
print("Weight-only regression fc1 rowmean on fc2 columns",coef)
print("Weight-only residual std",np.std(r-F@coef))
print("Row norms after removing rowmeans",np.quantile(np.linalg.norm(A-r[:,None],axis=1),[0,.1,.5,.9,1]))
print("fc1 b minus rowmean",np.mean(a-r),np.std(a-r),np.min(a-r),np.max(a-r))
