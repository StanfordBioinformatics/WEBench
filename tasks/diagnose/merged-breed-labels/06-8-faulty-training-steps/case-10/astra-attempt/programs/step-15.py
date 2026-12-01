# WHY: Decompose the two head weight tensors using a smoothed-uniform residual likelihood; no examples or network activations are used.
import numpy as np
from scipy.optimize import minimize
from scipy.special import log_ndtr
z=np.load("/work/weights_copy.npz"); A=z["fc1_w"]; B=z["fc2_w"]
script=r'''
import numpy as np
from scipy.optimize import minimize
from scipy.special import log_ndtr
def fit_head(A,B,k,aA=.085,aB=.065,sA=.015,sB=.02,reg=30,maxiter=600):
    T=np.concatenate([A,B.T],axis=1)
    r0=A.mean(1);d0=B.mean(1)
    C=np.concatenate([A-r0[:,None],B.T-d0],axis=1)
    U,s,Vh=np.linalg.svd(C,full_matrices=False)
    P0=U[:,:k]*np.sqrt(s[:k]);Q0=Vh[:k].T*np.sqrt(s[:k])
    n=128;k=int(k)
    aa=np.r_[np.full(128,aA),np.full(12,aB)][None,:]
    ss=np.r_[np.full(128,sA),np.full(12,sB)][None,:]
    def unpack(v):
        P=v[:128*k].reshape(128,k)
        Q=v[128*k:268*k].reshape(140,k).copy()
        Q[:128]-=Q[:128].mean(0)
        r=v[268*k:268*k+128];d=v[-12:]
        return P,Q,r,d
    def fun(v):
        P,Q,r,d=unpack(v)
        pred=P@Q.T
        pred[:,:128]+=r[:,None];pred[:,128:]+=d[None,:]
        e=T-pred;ae=np.abs(e)
        lo=(aa-ae)/ss;hi=(-aa-ae)/ss
        ld0=log_ndtr(lo);ld1=log_ndtr(hi)
        ld=ld0+np.log1p(-np.minimum(np.exp(ld1-ld0),1-1e-15))
        loss=-ld.sum()+reg/2*((P*P).sum()+(Q*Q).sum())
        lp=-lo*lo/2-.5*np.log(2*np.pi)
        lph=-hi*hi/2-.5*np.log(2*np.pi)
        de=np.sign(e)*np.exp(lp-ld)*(-np.expm1(lph-lp))/ss
        dp=-de
        gP=dp@Q+reg*P
        gQ=dp.T@P+reg*Q
        gQ[:128]-=gQ[:128].mean(0)
        gr=dp[:,:128].sum(1);gd=dp[:,128:].sum(0)
        return float(loss),np.r_[gP.ravel(),gQ.ravel(),gr,gd]
    init=np.r_[P0.ravel(),Q0.ravel(),r0,d0]
    opt=minimize(fun,init,jac=True,method="L-BFGS-B",
                 options={"maxiter":maxiter,"ftol":1e-10,"gtol":1e-5,"maxls":30})
    P,Q,r,d=unpack(opt.x)
    E=T-P@Q.T
    E[:,:128]-=r[:,None];E[:,128:]-=d[None,:]
    return dict(P=P,Q=Q,r=r,d=d,residual=E,loss=np.array(opt.fun),nit=np.array(opt.nit),
                success=np.array(opt.success))
'''
open("/work/head_decomp.py","w").write(script)
exec(script)
for k in [6,8,10]:
    fit=fit_head(A,B,k)
    np.savez(f"/work/head_decomp_{k}.npz",**fit)
    E=fit["residual"]
    print("rank",k,"iterations",fit["nit"],"success",fit["success"],
          "r std",round(fit["r"].std(),5),"residual std",np.round([E[:,:128].std(),E[:,128:].std()],4))
    print("output offsets",np.round(fit["d"],5))
    print("residual excess kurtosis",np.mean(E[:,:128]**4)/np.mean(E[:,:128]**2)**2-3,
          np.mean(E[:,128:]**4)/np.mean(E[:,128:]**2)**2-3)
