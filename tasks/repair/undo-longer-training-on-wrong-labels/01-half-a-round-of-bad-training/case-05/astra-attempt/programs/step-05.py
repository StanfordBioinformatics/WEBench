# WHY: Compare mechanistic drift models using only head-weight geometry, and estimate a midpoint output-weight shift.
import numpy as np
from scipy.optimize import least_squares
from scipy.special import expit
D=np.load('/work/source_weights.npz')
A=D['fc1_w']; B=D['fc2_w']; b=D['fc1_b']
m=A.mean(1); sd=A.std(1)
src=np.array([2,3,4,7,8,9]); tar=np.array([11,11,10,10,10,11])
X=np.column_stack([np.ones(128),(sd-sd.mean())/.01,(B.max(0)-B.max(0).mean())/.05])
def pieces(p,model):
    baseline=X@p[:3]
    amp,midshift,width,gatewidth=p[3:]
    Bs=B[src]+midshift
    Bt=B[tar]-midshift
    affinity=expit((Bs+.015)/gatewidth)
    terms=(Bs-Bt)*affinity
    mu=terms.mean(0)
    if model=="tanh":
        f=np.tanh(mu/width)
    else:
        f=mu/np.sqrt(mu**2+width**2*(np.mean(terms**2,axis=0)+.0004))
    return baseline,-amp*f
def fitting(model,index):
    lower=[-.03,-.03,-.03,.005,0,.003,.025]
    upper=[.03,.03,.03,.049,.04,.2 if model=="tanh" else 2.,.3]
    p0=[.003,.004,0,.025,.016,.03 if model=="tanh" else .5,.08]
    def fun(p):
        h,dr=pieces(p,model)
        # Broad priors constrain uncertain affinity width and baseline slopes.
        regularizer=np.array([(p[6]-.08)*.02,p[2]*.2])
        return np.r_[h[index]+dr[index]-m[index],regularizer]
    r=least_squares(fun,p0,bounds=(lower,upper),max_nfev=2500)
    return r.x
out={}
rng=np.random.default_rng(934)
perm=rng.permutation(128)
for model in ["tanh","normalized"]:
    p=fitting(model,np.arange(128))
    h,dr=pieces(p,model)
    print(model,"parameters baseline(3),amp,midshift,width,affinitywidth",np.round(p,6))
    print("residual sd",np.std(m-h-dr),"drift sd",dr.std(),"baseline mean",h.mean())
    cv=np.zeros(128); pars=[]
    for k in range(8):
        test=perm[k::8]; train=np.setdiff1d(np.arange(128),test)
        pk=fitting(model,train)
        hk,dk=pieces(pk,model)
        cv[test]=m[test]-hk[test]-dk[test]
        pars.append(pk)
    print("CV residual RMS",np.sqrt(np.mean(cv**2)))
    print("fold param mean",np.round(np.mean(pars,axis=0),5),"sd",np.round(np.std(pars,axis=0),5))
    print("full output drift estimate with .6 midpoint fraction",p[4]/.6)
    out[model+'_p']=p; out[model+'_drift']=dr; out[model+'_baseline']=h
    print("residual correlations to B labels",np.round(np.corrcoef(np.vstack([m-h-dr,B]))[0,1:],3))
np.savez('/work/drift_models.npz',**out)
