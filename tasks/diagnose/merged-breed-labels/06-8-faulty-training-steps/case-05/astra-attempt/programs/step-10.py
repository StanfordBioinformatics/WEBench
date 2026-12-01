# WHY: Compare all mappings using smooth, normalized output-weight contrasts rather than hard signs; only weight tensors are used.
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
for alpha in [0,.25,.5,.75,1]:
    S=.5*(1+alpha*np.tanh(V/.07))
    for scale in [.125,.375,.75,1.5]:
        results=[]
        for ts in tslist:
            d=np.zeros(128); q=np.zeros(128)
            for g,t in zip(groups,ts):
                if t>=0:
                    delta=V[t]-V[g]
                    d+=(S[g]*delta).sum(0)
                    q+=(S[g]*delta**2).sum(0)
            u=res(d/np.sqrt(d*d+scale*q+1e-20))
            corr=float(y@u/np.linalg.norm(y)/np.linalg.norm(u))
            amplitude=float(y@u/(u@u))
            results.append((corr,amplitude,ts))
        results.sort(reverse=True)
        print("selectivity",alpha,"normalizer",scale,
              [(round(c,5),round(a,5),t) for c,a,t in results[:3]])
