# WHY: Estimate a low-rank corruption direction using weight-to-weight relationships only.
import numpy as np
from scipy.optimize import least_squares
w=np.load("/work/source_weights.npz")
A=w["fc1_w"]; a=w["fc1_b"]; B=w["fc2_w"]; b=w["fc2_b"]
L=[0,3,6,7,8,10]; T=[1,2]; G=[4,5,9,11]
m=A.mean(1); s=B[T].mean(0)-B[L].mean(0)
sc=s-s.mean(); mc=m-m.mean()
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("m, s means/stds",m.mean(),m.std(),s.mean(),s.std())
print("univariate slope",sc@mc/(sc@sc))
X=np.c_[np.ones(128), B.T]
coef=np.linalg.lstsq(X,m,rcond=None)[0]
c=np.zeros(12);c[T]=.5;c[L]=-1/6
print("multivariate contrast coefficient",coef[1:]@c/(c@c))
print("multivariate residual std",np.std(m-X@coef))
print("bins sorted by centered output contrast: s,m,a,Bmean,Bnorm")
for ids in np.array_split(np.argsort(sc),12):
    print(len(ids),*[np.mean(z[ids]) for z in (sc,m,a,B.mean(0),np.linalg.norm(B-B.mean(0),axis=0))])
for k in [.025,.05,.075,.1,.15,.25,1]:
    z=np.tanh(sc/k);z-=z.mean()
    fit=z@mc/(z@z)
    print("tanh weight scale",k,"coefficient",fit,"residual std",np.std(mc-fit*z))
proj=(sc@A)/(sc@sc)
print("fc1 per-column projection quantiles",np.quantile(proj,[0,.05,.1,.25,.5,.75,.9,.95,1]))
print("projection",proj)
print("column projection correlation with conv6 summaries")
for key,z in [
    ("conv6 bias",w["conv6_b"]),
    ("conv6 filter norm",np.linalg.norm(w["conv6_w"].reshape(128,-1),axis=1)),
    ("conv6 filter sum",w["conv6_w"].sum((1,2,3))),
    ("attention",w["attn_q"]),
    ("A column mean",A.mean(0)),("A column norm",np.linalg.norm(A,axis=0))]:
    print(key,np.corrcoef(proj,z)[0,1])
print("fc2 weight row quantiles")
for i in range(12):
    print(i,np.quantile(B[i],[0,.05,.1,.25,.5,.75,.9,.95,1]))
# Summaries of within-group contrast energies are independent of common output row shifts.
for ids in ([0,1,3,6],[2,7,8,10],G):
    Q=B[ids]-B[ids].mean(0)
    print("group",ids,"contrast norms",np.linalg.norm(Q,axis=1),"row means",Q.mean(1))
print("bias projection slope",sc@(a-a.mean())/(sc@sc))
