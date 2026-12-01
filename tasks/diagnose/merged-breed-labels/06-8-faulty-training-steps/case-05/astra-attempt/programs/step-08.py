# WHY: Compare nonlinear directions derived solely from output weights, including after removing linear class-weight alignment.
import numpy as np
from itertools import product
W=np.load("/work/weights.npz")
A,V,b=W["fc1_w"],W["fc2_w"],W["fc1_b"]
groups=[[0,3,5,8],[1,2,6,7],[4,9,10,11]]
tslist=[t for t in product(*[[-1]+g for g in groups]) if t!=(-1,-1,-1)]
y=A.mean(1)
Zm=np.c_[np.ones(128),A.std(1),V.std(0),V.max(0),V.mean(0),b]
Zlin=np.c_[Zm,V.T]
np.set_printoptions(precision=5,suppress=True)
for remove_linear,Z in [(False,Zm),(True,Zlin)]:
    Q=np.linalg.qr(Z)[0]
    res=lambda x:x-Q@(Q.T@x)
    yr=res(y)
    print("\nRemove linear output-weight structure:",remove_linear)
    for alpha in [0,.25,.5,.75,1]:
        S=1+alpha*np.tanh(V/.07)
        results=[]
        for ts in tslist:
            d=np.zeros(128)
            for g,t in zip(groups,ts):
                if t>=0:
                    d+=np.sum((V[t]-V[g])*S[g],axis=0)
            u=res(np.sign(d))
            corr=yr@u/np.linalg.norm(yr)/np.linalg.norm(u)
            results.append((float(corr),ts))
        results.sort(reverse=True)
        print("weight-selectivity",alpha,"top four",results[:4])
# First-layer biases provide a noisier, separate parameter summary.
Q=np.linalg.qr(Zm[:,:-1])[0]
rb=b-Q@(Q.T@b)
print("\nBias alignment for selected mappings:")
for ts in [(0,1,9),(0,-1,9),(-1,1,9),(0,1,-1),(5,1,9)]:
    d=sum((4*V[t]-V[g].sum(0) for g,t in zip(groups,ts) if t>=0),start=np.zeros(128))
    u=np.sign(d); u=u-Q@(Q.T@u)
    print(ts,float(rb@u/np.linalg.norm(rb)/np.linalg.norm(u)))
