# WHY: Use fc1 bias values, their known initialization range, and weight-derived update directions as an independent weight-only check.
import numpy as np
from scipy.special import expit, log_ndtr
from scipy.optimize import minimize
z=np.load("/work/weights_copy.npz"); A=z["fc1_w"]; B=z["fc2_w"]; y=z["fc1_b"]
ca=np.load("/work/candidates.npz"); maps=ca["maps"]; names=ca["names"]
Z=np.column_stack([np.linalg.norm(A,axis=1),np.linalg.norm(B,axis=0),B.max(0)])
Z=(Z-Z.mean(0))/Z.std(0)
all_scores=[]
for nuisance in [0,1]:
    X=np.ones((128,1)) if not nuisance else np.column_stack([np.ones(128),Z])
    for sig in [.01,.02,.03]:
        res=[]
        for gt in [0,1,2,4]:
            for neff in [16,64]:
                sc=[]
                for m in maps:
                    ct=np.bincount(m,minlength=12)
                    sh=np.where(ct==0,-.005,np.where(ct>1,.005,0.))
                    BB=B-sh[:,None]
                    G=np.ones_like(BB) if gt==0 else expit(gt*(BB-BB.mean(0))/BB.std())
                    E=BB[m]-BB;mu=(G*E).mean(0)
                    var=np.maximum((G*E**2).mean(0)-mu**2,0)
                    delta=.006*mu/np.sqrt(mu**2+var/neff+1e-9)
                    yy=y-delta
                    def fun(co):
                        e=yy-X@co;ae=np.abs(e);aa=1/np.sqrt(128)
                        lo=(aa-ae)/sig;hi=(-aa-ae)/sig
                        l0=log_ndtr(lo);l1=log_ndtr(hi)
                        ld=l0+np.log1p(-np.minimum(np.exp(l1-l0),1-1e-15))
                        lp=-lo**2/2-.5*np.log(2*np.pi)
                        lph=-hi**2/2-.5*np.log(2*np.pi)
                        de=np.sign(e)*np.exp(lp-ld)*(-np.expm1(lph-lp))/sig
                        reg=np.r_[0,np.ones(len(co)-1)/.015**2]
                        return -ld.sum()+.5*np.dot(reg*co,co),-X.T@de+reg*co
                    ini=np.zeros(X.shape[1]);ini[0]=yy.mean()
                    fit=minimize(fun,ini,jac=True,method="BFGS",options={"gtol":1e-5,"maxiter":80})
                    sc.append(-fit.fun)
                res.append(sc)
        sc=np.mean(res,axis=0);sc-=sc.max();all_scores.append(sc)
        ix=np.argsort(sc)[-6:][::-1]
        print("nuisance",nuisance,"sigma",sig,[(tuple(names[i]),round(sc[i],3)) for i in ix])
sc=np.mean(all_scores,axis=0);ix=np.argsort(sc)[-12:][::-1]
print("combined",[(tuple(names[i]),round(sc[i]-sc.max(),3)) for i in ix])
np.savez("/work/bias_scores.npz",scores=np.array(all_scores),names=names)
