# WHY: Assess output-offset uncertainty against first-layer weight drift, without evaluating network behavior.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=6,suppress=True,linewidth=180)
A=W["fc1_w"]; b=W["fc1_b"]; B=W["fc2_w"]
cal=np.load("/work/calibration.npz"); drem=cal["drem"]
rem=np.array([2,5,7,9,10,11]); tar=np.array([4,8]); cats=np.array([0,1,3,6]); match=np.array([8,4,8,4,8,4])
classes=np.r_[rem,cats]
rng=np.random.default_rng(154); fold=np.empty(128,dtype=int); fold[rng.permutation(128)]=np.arange(128)%8
def assess(extra_removed,target_offset):
    B0=B.copy(); B0[rem]+=drem+extra_removed; B0[tar]-=target_offset
    Bm=(B+B0)/2
    q=softmax(10*B0,axis=0)[classes].T
    d=np.r_[Bm[match]-Bm[rem],.4*(Bm[cats]-Bm[tar].mean(0))].T
    m=(q*d).sum(1); v=(q*d*d).sum(1)
    raw=m/np.sqrt(m*m+.3*v+1e-12)
    strength=B0.std(0)-B0.std(0).mean()
    vals=[]
    for full in [False,True]:
        X=np.c_[np.ones(128),raw,strength]
        if full: X=np.c_[X,B0.T-B0.mean(0)[:,None]]
        t=np.linalg.lstsq(X,A.mean(1),rcond=None)[0]
        res=np.std(A.mean(1)-X@t)
        cv=np.empty(128)
        for k in range(8):
            ix=fold!=k
            cv[~ix]=X[~ix]@np.linalg.lstsq(X[ix],A.mean(1)[ix],rcond=None)[0]
        vals.extend([res,np.sqrt(np.mean((cv-A.mean(1))**2)),t[0],t[1]])
    return vals
print("target_offset; simple residual,CV,intercept,tau; full-weight residual,CV,intercept,tau")
for dt in [0,.005,.0092544584,.015,.02,.025,.03,.035]:
    print(dt,np.array(assess(0,dt)))
print("Removed correction uncertainty at fixed recipient offset 0.009254:")
for dr in [-.008,-.004,0,.004,.008]:
    print(dr,np.array(assess(dr,float(cal["dtar"]))))
