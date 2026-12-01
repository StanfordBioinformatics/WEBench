# WHY: Test whether the leading mapping is stable across weight summaries and shift-invariant controls.
import numpy as np
from scipy.stats import skew, kurtosis
from itertools import product
W=np.load("/work/weights.npz")
A,V,b=W["fc1_w"],W["fc2_w"],W["fc1_b"]
groups=[[0,3,5,8],[1,2,6,7],[4,9,10,11]]
cand=[]
for ts in product(*[[-1]+g for g in groups]):
    if ts==(-1,-1,-1):continue
    d=sum((4*V[t]-V[g].sum(0) for g,t in zip(groups,ts) if t>=0),start=np.zeros(128))
    cand.append((ts,d))
controls={
    "intercept":np.ones((128,1)),
    "maturity":np.c_[np.ones(128),A.std(1),V.std(0),V.max(0),V.mean(0)],
    "maturity_bias":np.c_[np.ones(128),A.std(1),V.std(0),V.max(0),V.mean(0),b],
    "shape":np.c_[np.ones(128),A.std(1),V.std(0),V.max(0),V.mean(0),b,skew(A,axis=1),kurtosis(A,axis=1)]
}
summaries={
    "mean":A.mean(1),
    "median":np.median(A,axis=1),
    "trimmed_mean":np.sort(A,axis=1)[:,12:-12].mean(1),
    "outer_quartile_center":(np.quantile(A,.125,axis=1)+np.quantile(A,.875,axis=1))/2,
    "outer_decile_center":(np.quantile(A,.05,axis=1)+np.quantile(A,.95,axis=1))/2,
}
for zn,Z in controls.items():
    Q=np.linalg.qr(Z)[0]
    res=lambda x:x-Q@(Q.T@x)
    for yn,y in summaries.items():
        yr=res(y)
        results=[]
        for ts,d in cand:
            ur=res(np.sign(d))
            corr=yr@ur/np.linalg.norm(yr)/np.linalg.norm(ur)
            results.append((float(corr),ts))
        results.sort(reverse=True)
        print(zn,yn,results[:3])
print("\nFrozen final convolution channel norms and biases:")
K=W["conv6_w"].reshape(128,-1)
kn=np.linalg.norm(K,axis=1)
kb=W["conv6_b"]
for n,x in [("norm",kn),("bias",kb)]:
    print(n,"quantiles",np.quantile(x,[0,.1,.25,.5,.75,.9,1]))
print("fc1 class-alignment coefficient means and positive fractions:")
X=np.c_[np.ones(128),V.T]
L=np.linalg.lstsq(X,A,rcond=None)[0][1:]
print(np.c_[L.mean(1),L.std(1),(L>0).mean(1)])
