# WHY: Decompose correlations between weight tensors to estimate broad, low-rank fine-tuning drift.
import numpy as np
W=np.load("/work/weights.npz"); A=W["fc1_w"]; b=W["fc1_b"]; B=W["fc2_w"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
m=A.mean(1)
D=np.stack([B[10]-B[[4,7,8]].mean(0), B[11]-B[[2,3,9]].mean(0)],axis=1)
X=np.c_[np.ones(128),D,B.mean(0)]
coef=np.linalg.lstsq(X,m,rcond=None)[0]
res=m-X@coef
print("rowmean regression [intercept,dog,cat,Bcommon]",coef)
print("rowmean sd original/residual",m.std(),res.std())
print("bias regression",np.linalg.lstsq(X,b,rcond=None)[0])
print("bias sd original/residual",b.std(),(b-X@np.linalg.lstsq(X,b,rcond=None)[0]).std())
Xfull=np.c_[np.ones(128), B.T]
coef2=np.linalg.lstsq(Xfull,m,rcond=None)[0]
print("all-output rowmean regression",coef2)
print("all-output residual sd",(m-Xfull@coef2).std())
print("rowmean conditional alignment",B@(m-m.mean()))
print("contrast corr",np.corrcoef(np.c_[m,D].T))
# Row-centered first-layer weight directions preserve nonuniform feature structure.
Ac=A-A.mean(1,keepdims=True)
print("A row-centered top singulars",np.linalg.svd(Ac,compute_uv=False)[:15])
print("Amean vs Acenter rownorm",np.corrcoef(m,np.linalg.norm(Ac,axis=1))[0,1])
print("first-layer column means",np.quantile(A.mean(0),[0,.1,.5,.9,1]))
# Compare class-specific alignment after removing common feature direction.
print("B Acenter norms",np.linalg.norm((B-B.mean(0))@Ac,axis=1))
# Weight-space projection of first layer onto output class row span.
P=np.linalg.lstsq(B.T, A,rcond=None)[0]
print("coefficient row means",P.mean(1))
print("coefficient centered row norms",np.linalg.norm(P-P.mean(1,keepdims=True),axis=1))
print("D projection to row-centered A norms",np.linalg.norm(D.T@Ac,axis=1))
