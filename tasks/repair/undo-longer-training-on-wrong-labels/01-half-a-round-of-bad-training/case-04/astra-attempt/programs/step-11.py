# WHY: Estimate the inverse common-mode update from clearly trained weight columns, with inactive-column sensitivity checks.
import numpy as np
W=np.load("/work/weights.npz")
A,B=W["fc1_w"],W["fc2_w"]
m=A.mean(1); sa=A.std(1); sb=B.std(0)
src=np.array([2,5,8,9,10,11]); rec=np.array([3,6,3,6,3,6])
ok=np.array([0,1,4,7]); dst=np.array([3,6])
pa=np.clip((sa-.054)/.009,0,1)
pb=np.clip((sb-.052)/.015,0,1)
p=1-(1-pa)*(1-pb)
# Soft activity estimate from incoming/outgoing weight variance only.
cs=-(p@(B[src].mean(0)-B[ok].mean(0)))/(p@p)
cd=-(p@(B[dst].mean(0)-B[ok].mean(0)))/(p@p)
print("p mean/quantiles",p.mean(),np.quantile(p,[0,.1,.5,.9,1]))
print("balanced-role correction amplitudes",cs,cd)
Br=B.copy(); Br[src]+=cs*p; Br[dst]+=cd*p
Br-=Br.mean(0,keepdims=True)
D=(Br[src]-Br[rec]).mean(0)
Q=((Br[src]-Br[rec])*np.maximum(Br[src],0)).mean(0)
base=np.column_stack([np.ones(128),sa,Br.std(0),Br.max(0)])
np.set_printoptions(precision=5,suppress=True,linewidth=180)
masks={
"all":np.ones(128,dtype=bool),
"p>.5":p>.5,
"p>.8":p>.8,
"Bstd>.060":sb>.060,
"either strong":(sa>.060)|(sb>.065),
}
for name,mask in masks.items():
    X=np.column_stack([base,D,Q])
    cf=np.linalg.lstsq(X[mask],m[mask],rcond=None)[0]
    corr=-(cf[-2]*D+cf[-1]*Q)*p
    print(name,"n",mask.sum(),"coef",cf[-2:],
          "R2",1-np.var((m-X@cf)[mask])/np.var(m[mask]),
          "corr mean/std",corr.mean(),corr.std())
    print("corrected m q",np.quantile(m+corr,[0,.05,.5,.95,1]))
# A model that explicitly distinguishes the nearly-untrained baseline.
X=np.column_stack([base,p,D*p,Q*p])
cf=np.linalg.lstsq(X,m,rcond=None)[0]
print("with p baseline: coefs",cf,"R2",1-np.var(m-X@cf)/np.var(m))
print("drift mean",np.mean(cf[-2]*D*p+cf[-1]*Q*p))
np.savez("/work/analysis_activity.npz",p=p,cs=cs,cd=cd)
