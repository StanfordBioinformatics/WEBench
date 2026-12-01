# WHY: Separate mislabelling-aligned drift from class-independent unit-strength effects using only head weights.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=W["fc1_w"]; b=W["fc1_b"]; B=W["fc2_w"]
rem=np.array([2,5,7,9,10,11]); targets=np.array([8,4,8,4,8,4]); cats=np.array([0,1,3,6])
B0=B.copy(); B0[rem]+=.025; B0[[4,8]]-=.018
Bm=(B+B0)/2; diff=Bm[targets]-Bm[rem]
am=A.mean(1); z=B[cats].mean(0)-B[rem].mean(0)
q=softmax(10*B0,axis=0)[rem]
m=(q*diff).sum(0); second=(q*diff**2).sum(0)
u=m/np.sqrt(m*m+.6*second+1e-12)
rng=np.random.default_rng(154); fold=np.empty(128,dtype=int); fold[rng.permutation(128)]=np.arange(128)%8
nuisances={
"none": np.empty((128,0)),
"B0std":B0.std(0)[:,None],
"Astd":A.std(1)[:,None],
"B0std,Astd":np.c_[B0.std(0),A.std(1)],
"B0max,mean":np.c_[B0.max(0),B0.mean(0)],
"B0std,max,mean":np.c_[B0.std(0),B0.max(0),B0.mean(0)]
}
for name,N in nuisances.items():
    X=np.c_[np.ones(128),u,z,N-N.mean(0)]
    t=np.linalg.lstsq(X,am,rcond=None)[0]
    fit=X@t; cv=np.empty(128)
    for k in range(8):
        mask=fold!=k
        cv[~mask]=X[~mask]@np.linalg.lstsq(X[mask],am[mask],rcond=None)[0]
    print(name,"coefficients",t,"weight residual",np.std(am-fit),"CV",np.sqrt(np.mean((cv-am)**2)))
    print("  bias coefficients",np.linalg.lstsq(X,b,rcond=None)[0])
print("B0std vs Amean",np.corrcoef(B0.std(0),am)[0,1])
X=np.c_[np.ones(128),u,z]
t=np.linalg.lstsq(X,am,rcond=None)[0]
drift=X[:,1:]@t[1:]
linX=np.c_[np.ones(128),B[[4,8]].mean(0)-B[rem].mean(0),z]
lincoef=np.linalg.lstsq(linX,am,rcond=None)[0]
lindrift=linX[:,1:]@lincoef[1:]
print("Drift means/std/minmax: linear",lindrift.mean(),lindrift.std(),lindrift.min(),lindrift.max())
print("Drift means/std/minmax: nonlinear",drift.mean(),drift.std(),drift.min(),drift.max())
labels=B0.argmax(0)
print("By corrected dominant output: count, source mean, linear drift, nonlinear drift, nonlinear corrected mean")
for j in range(12):
    ix=labels==j
    print(j,ix.sum(),np.array([am[ix].mean(),lindrift[ix].mean(),drift[ix].mean(),(am-drift)[ix].mean()]) if ix.any() else None)
print("fc2 upper-tail role estimates")
for quant in [.7,.8,.9,.95,.975]:
    qs=np.quantile(B,quant,axis=1)
    print(quant,qs, "cat-minus-deleted",qs[cats].mean()-qs[rem].mean(),
          "recipient-minus-cat",qs[[4,8]].mean()-qs[cats].mean())
np.savez("/work/drift_models.npz",linear=lindrift,nonlinear=drift,nonlinear_basis=u,cat_basis=z)
