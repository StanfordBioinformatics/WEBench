# WHY: Analyze candidate-specific output-weight translations and their consistency with first-layer weight shifts; no network behavior is evaluated.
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
def status(ts):
    s=np.zeros(12)
    for g,t in zip(groups,ts):
        if t>=0:
            s[g]=-1
            s[t]=1
    return s
print("First-layer alignment after a midpoint correction of the output weights:")
for mid in [0,.002,.004]:
    for alpha in [0,.25,.5,.75]:
        results=[]
        for ts in tslist:
            Vm=V-mid*status(ts)[:,None]
            S=.5*(1+alpha*np.tanh(Vm/.07))
            d=np.zeros(128); q=np.zeros(128)
            for g,t in zip(groups,ts):
                if t>=0:
                    delta=Vm[t]-Vm[g]
                    d+=(S[g]*delta).sum(0)
                    q+=(S[g]*delta**2).sum(0)
            u=res(d/np.sqrt(d*d+.375*q+1e-20))
            c=float(y@u/np.linalg.norm(y)/np.linalg.norm(u))
            amp=float(y@u/(u@u))
            results.append((c,amp,ts))
        results.sort(reverse=True)
        print("mid",mid,"selectivity",alpha,[(round(c,5),round(a,5),t) for c,a,t in results[:3]])
# Estimate the uncertainty of an output-row mean from the within-row weight covariance.
C=np.cov(V)/128
for shrink in [0,.5,1]:
    Cs=(1-shrink)*C+shrink*np.diag(np.diag(C))
    P=np.linalg.inv(Cs)
    e=np.ones(12)
    P=P-np.outer(P@e,P@e)/(e@P@e)
    print("\nOutput-mean translation scores, covariance shrinkage",shrink)
    for delta in [.004,.006,.008]:
        r=[]
        for ts in tslist:
            m=V.mean(1)-delta*status(ts)
            score=float(-.5*m@P@m)
            r.append((score,ts))
        r.sort(reverse=True)
        dct={t:s for s,t in r}
        print("full shift",delta,"top",r[:3],
              "score difference all-three minus B-healthy",dct[(0,1,9)]-dct[(0,-1,9)])
