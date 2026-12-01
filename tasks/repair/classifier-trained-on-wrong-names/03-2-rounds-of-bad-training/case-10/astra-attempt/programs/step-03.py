# WHY: Examine head geometry and weight distributions to distinguish shared fault drift from class-selective structure.
import numpy as np
A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"])
B=np.asarray(W["fc2_w"]); b=np.asarray(W["fc2_b"])
src=[2,3,4,6,7,8,9,10,11]; dst=[0,1,5]
G=np.zeros((3,12))
for j,g in enumerate([[0,3,6,7],[1,2,4,11],[5,8,9,10]]): G[j,g]=.25
R=np.array([B[d]-B[s].mean(0) for d,s in [(0,[3,6,7]),(1,[2,4,11]),(5,[8,9,10])]])
m=A.mean(1)
print("rows sorted by fc1 mean: unit, mean, std, bias, output mean, srcmean, dstmean, output norm")
for i in np.argsort(m)[::3]:
    print(i,*np.round([m[i],A[i].std(),a[i],B[:,i].mean(),B[src,i].mean(),B[dst,i].mean(),np.linalg.norm(B[:,i])],4))
print("rowmean histogram",np.histogram(m,bins=16))
print("per-output norm after mean removal",np.round(np.linalg.norm(B-B.mean(1,keepdims=True),axis=1),4))
u,s,v=np.linalg.svd(A,full_matrices=False)
print("top fc1 right singular direction means and conv6 bias, q correlations")
for i in range(12):
    print(i,round(s[i],4),round(v[i].mean()*np.sqrt(128),4),
          round(np.corrcoef(v[i],W["conv6_b"])[0,1],4),
          round(np.corrcoef(v[i],W["attn_q"])[0,1],4))
X=np.c_[np.ones(128),R.T]
coef=np.linalg.lstsq(X,m,rcond=None)[0]
r=m-X@coef
print("mean regression on target/source contrasts",coef,"resid std",r.std(),"original",m.std())
print("resid quantiles",np.quantile(r,[0,.1,.25,.5,.75,.9,1]))
C=B-B.mean(0)
F=np.c_[A,a]
print("fc2 weighted fc1 Gram",np.round(C@F@F.T@C.T,3))
print("fc2 contrast weights vs fc1 bias regression",np.linalg.lstsq(X,a,rcond=None)[0])
print("fc2 group Gram",np.round(G@C@C.T@G.T,3))
print("fc1 row means and output contrast by quantile")
for inds in np.array_split(np.argsort(m),8):
    print(len(inds),"m",round(m[inds].mean(),4),"std",round(A[inds].std(),4),
          "bias",round(a[inds].mean(),4),"src",np.round(B[src][:,inds].mean(1),3),
          "dst",np.round(B[dst][:,inds].mean(1),3))
