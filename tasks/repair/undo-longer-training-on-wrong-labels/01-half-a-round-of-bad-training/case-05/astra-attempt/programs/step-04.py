# WHY: Fit only weight statistics to a smooth signed-update model, estimating the dominant shared-coordinate Adam drift.
import numpy as np
from scipy.optimize import least_squares
D=np.load('/work/source_weights.npz'); A=D['fc1_w']; B=D['fc2_w']; b=D['fc1_b']
m=A.mean(1); sd=A.std(1)
src=np.array([2,3,4,7,8,9]); targets=np.array([11,11,10,10,10,11])
d=(B[src]-B[targets]).mean(0)
# Baseline descriptors are permutation-invariant across the output labels.
F=np.column_stack([np.ones(128), sd-sd.mean(), B.max(0)-B.max(0).mean(),
                  B.mean(0)-B.mean(), b-m-(b-m).mean()])
for basecols in [[0],[0,1],[0,1,2],[0,1,2,3],[0,1,2,3,4]]:
    X=F[:,basecols]
    def fun(p):
        coef=p[:X.shape[1]]
        amp,center,scale=p[-3:]
        return X@coef-amp*np.tanh((d+center)/scale)-m
    fit=least_squares(fun,np.r_[np.zeros(X.shape[1]),.025,.035,.04],
                      bounds=(np.r_[np.full(X.shape[1],-5.),0.,-.1,.001],
                              np.r_[np.full(X.shape[1],5.),.08,.15,.5]),
                      max_nfev=3000)
    print("cols",basecols,"coef",np.round(fit.x[:-3],5),
          "amp/offset/width",np.round(fit.x[-3:],5),
          "resid_sd",np.std(fun(fit.x)))
    drift=-fit.x[-3]*np.tanh((d+fit.x[-2])/fit.x[-1])
    print("estimated drift quantiles",np.round(np.percentile(drift,[0,10,25,50,75,90,100]),5),
          "baseline mean",np.mean(m-drift))
# Estimate nonlinear gating's relationship to drift, across plausible output-shift corrections.
for shift in [.015,.02,.025,.03]:
    Bh=B.copy(); Bh[src]+=shift; Bh[[10,11]]-=shift
    for gate_width in [.04,.08,.15,1e6]:
        from scipy.special import expit
        gate=expit((Bh[src]+.015)/gate_width)
        grad=((Bh[src]-Bh[targets])*gate).mean(0)
        X=F[:,:3]
        def fun(p):
            return X@p[:3]-p[3]*np.tanh((grad+p[4])/p[5])-m
        fit=least_squares(fun,[0,0,0,.025,0,.03],
                         bounds=([-1,-5,-5,0,-.2,.001],[1,5,5,.08,.2,.5]),
                         max_nfev=2000)
        print("gate",shift,gate_width,"coef",np.round(fit.x,5),"sd",np.std(fun(fit.x)))
np.savez('/work/weight_descriptors.npz', rowmean=m, descriptor=F, difference=d)
