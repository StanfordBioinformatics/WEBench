# WHY: Calibrate output-row shifts from unaffected weight distributions and cross-check incoming biases.
import numpy as np
from scipy.special import expit
np.set_printoptions(precision=5,suppress=True,linewidth=180)
W=np.load("/work/source_weights.npz")
A=W["fc1_w"]; b=W["fc1_b"]; B=W["fc2_w"]
un=np.array([2,3,8,10]); cat=np.array([0,4,7]); dog=np.array([5,6,11])
Ac=A-A.mean(1)[:,None]
signal=np.sum(Ac**2,axis=1)
a=np.clip((signal-.32)/.15,0,1)
print("structural participation quantiles",np.quantile(a,[0,.05,.1,.2,.3,.5,.75,1]),"sum",a.sum())
print("weak-column indices",np.where(a<.5)[0])
ix=a>.8
print("strong columns:",ix.sum())
sd=B[:,ix].std(1)
ps=[.75,.8,.85,.9,.95]
quant=np.quantile(B[:,ix],ps,axis=1).T
print("row std and upper quantiles:\n",np.c_[sd,quant])
est=[]
for k,p in enumerate(ps):
    # Compare weight distributions, not input-dependent network behavior.
    X=np.c_[np.ones(4),sd[un]]
    coef=np.linalg.lstsq(X,quant[un,k],rcond=None)[0]
    delta=coef[0]+coef[1]*sd-quant[:,k]
    est.append(delta)
    print("q",p,"ref intercept/slope",coef,"shift estimate",delta,
          "group medians",np.median(delta[cat]),np.median(delta[dog]),delta[[1,9]])
print("upper-quantile median estimates",np.median(est,axis=0))
Bc=B.copy(); Bc[cat]+=.027; Bc[dog]+=.034; Bc[[1,9]]-=.019
E=np.linalg.norm(Bc-Bc.mean(0),axis=0)
N=np.c_[np.ones(128),Bc[[0,1,4,7]].mean(0),Bc[[5,6,9,11]].mean(0),
        Bc[un].T,E,np.linalg.norm(Ac,axis=1)]
qs={}
qs["raw"]=np.c_[B[1]-B[cat].mean(0),B[9]-B[dog].mean(0)]
q=np.stack([np.mean((B[t]-B[r])*expit((Bc[r]+.04)/.05),axis=0)
            for r,t in [(cat,1),(dog,9)]],axis=1)
qs["weighted"]=.08*np.tanh(q/.08)
for name,q in qs.items():
    for use in ["all","strong"]:
        ii=np.ones(128,dtype=bool) if use=="all" else ix
        X=np.c_[N,q]
        for yn,y in [("mean",A.mean(1)),("bias",b)]:
            coef=np.linalg.lstsq(X[ii],y[ii],rcond=None)[0]
            print(name,use,yn,"contrast coeff",coef[-2:],"resstd",np.std(y[ii]-X[ii]@coef))
np.savez("/work/drift_statistics.npz",participation=a,quantile_shifts=np.array(est))
