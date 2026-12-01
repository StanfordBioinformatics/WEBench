# WHY: Test a weight-only attenuation for nearly untrained hidden units and its effect on the drift estimate.
import numpy as np
W=np.load("/work/weights.npz")
A,B=W["fc1_w"],W["fc2_w"]
m=A.mean(1); sd=A.std(1)
src=np.array([2,5,8,9,10,11]); rec=np.array([3,6,3,6,3,6])
np.set_printoptions(precision=5,suppress=True,linewidth=180)
ps={
"none":np.ones(128),
"linear_050_060":np.clip((sd-.050)/.010,0,1),
"linear_050_063":np.clip((sd-.050)/.013,0,1),
"linear_051_062":np.clip((sd-.051)/.011,0,1),
"sigmoid_056_003":1/(1+np.exp(-(sd-.056)/.003)),
}
for name,p in ps.items():
    Br=B.copy()
    Br[src]+=.030*p[None,:]/p.mean()
    Br[[3,6]]-=.025*p[None,:]/p.mean()
    Br-=Br.mean(0,keepdims=True)
    D=(Br[src]-Br[rec]).mean(0)*p
    Q=((Br[src]-Br[rec])*np.maximum(Br[src],0)).mean(0)*p
    X=np.column_stack([np.ones(128),sd,Br.std(0),Br.max(0),D,Q])
    cf=np.linalg.lstsq(X,m,rcond=None)[0]
    correction=-(cf[-2]*D+cf[-1]*Q)
    print(name, "pmean",p.mean(),"coefs",cf[-2:],"R2",1-np.var(m-X@cf)/np.var(m),
          "corr mean/std",correction.mean(),correction.std(),
          "corrected m q",np.quantile(m+correction,[0,.05,.5,.95,1]))
    ix=sd<.055
    print(" nearly-init units:",ix.sum(),"before/after mean",m[ix].mean(),(m+correction)[ix].mean())
    print(" corrected B row means",(Br+Br.mean(0,keepdims=True)).mean(1))
