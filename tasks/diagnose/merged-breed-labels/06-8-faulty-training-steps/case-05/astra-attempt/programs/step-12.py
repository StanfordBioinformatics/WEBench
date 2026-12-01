# WHY: Combine the first-layer coherence and output-row translation statistics, with explicit sensitivity to prior-offset uncertainty.
import numpy as np
from itertools import product
W=np.load("/work/weights.npz")
A,V,b=W["fc1_w"],W["fc2_w"],W["fc1_b"]
groups=[[0,3,5,8],[1,2,6,7],[4,9,10,11]]
tslist=[t for t in product(*[[-1]+g for g in groups]) if t!=(-1,-1,-1)]
Z=np.c_[np.ones(128),A.std(1),V.std(0),V.max(0),V.mean(0),b]
Q=np.linalg.qr(Z)[0]
res=lambda x:x-Q@(Q.T@x)
y=res(A.mean(1))
C=np.cov(V)/128
C=.5*C+.5*np.diag(np.diag(C))
P=np.linalg.inv(C)
e=np.ones(12)
P-=np.outer(P@e,P@e)/(e@P@e)
def status(ts):
    s=np.zeros(12)
    for g,t in zip(groups,ts):
        if t>=0:
            s[g]=-1; s[t]=1
    return s
for alpha in [0,.25,.5,.75]:
    scores=[]
    for ts in tslist:
        st=status(ts)
        Vm=V-.003*st[:,None]
        S=.5*(1+alpha*np.tanh(Vm/.07))
        d=np.zeros(128); q=np.zeros(128)
        for g,t in zip(groups,ts):
            if t>=0:
                delta=Vm[t]-Vm[g]
                d+=(S[g]*delta).sum(0)
                q+=(S[g]*delta**2).sum(0)
        u=res(d/np.sqrt(d*d+.375*q+1e-20))
        amp=np.clip(y@u/(u@u),0,.008)
        residual=y-amp*u
        head_score=-.5*(128-Z.shape[1])*np.log(residual@residual/(y@y))
        m=V.mean(1)-.006*st
        output_score=-.5*m@P@m
        scores.append((head_score,output_score,ts))
    for weight in [.25,.5,1]:
        ranked=sorted([(float(h+weight*v),t,float(h),float(v)) for h,v,t in scores],reverse=True)
        print("selectivity",alpha,"output-statistic weight",weight)
        print([(round(s,4),t,round(h,4),round(v,4)) for s,t,h,v in ranked[:5]])
