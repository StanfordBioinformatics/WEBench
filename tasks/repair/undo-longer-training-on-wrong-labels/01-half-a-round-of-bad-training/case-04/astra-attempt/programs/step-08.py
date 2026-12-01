# WHY: Quantify uncertainty in the weight-only inverse-update model under plausible scalar Adam shifts.
import numpy as np
W=np.load("/work/weights.npz")
A,B,b=W["fc1_w"],W["fc2_w"],W["fc1_b"]
m=A.mean(1); sd=A.std(1)
src=np.array([2,5,8,9,10,11]); rec=np.array([3,6,3,6,3,6])
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for cs in [.025,.030,.035]:
    for cd in [.015,.025,.035]:
        Br=B.copy(); Br[src]+=cs; Br[[3,6]]-=cd
        Br-=Br.mean(0,keepdims=True)
        D=(Br[src]-Br[rec]).mean(0)
        Q=((Br[src]-Br[rec])*np.maximum(Br[src],0)).mean(0)
        base=np.column_stack([np.ones(128),sd,Br.std(0),Br.max(0)])
        X=np.column_stack([base,D,Q])
        cf=np.linalg.lstsq(X,m,rcond=None)[0]
        drift=cf[-2]*D+cf[-1]*Q
        print(cs,cd,"coef",cf[-2:],"R2",1-np.var(m-X@cf)/np.var(m),
              "correction mean/std", -drift.mean(),drift.std(),
              "corrected m q",np.quantile(m-drift,[.05,.5,.95]))
        if cs==.03 and cd==.025:
            cb=np.linalg.lstsq(X,b,rcond=None)[0]
            e=b-X@cb
            se=np.sqrt(np.diag(np.linalg.pinv(X.T@X))*np.sum(e**2)/(128-X.shape[1]))
            print("bias fit", cb,"standard errors",se)
            correction=-drift
            print("correction by largest corrected outgoing weight:")
            top=Br.argmax(0)
            for k in range(12):
                ix=(top==k)&(sd>.055)
                print(k,ix.sum(),"before/after m",m[ix].mean() if ix.any() else 0,
                      (m+correction)[ix].mean() if ix.any() else 0)
