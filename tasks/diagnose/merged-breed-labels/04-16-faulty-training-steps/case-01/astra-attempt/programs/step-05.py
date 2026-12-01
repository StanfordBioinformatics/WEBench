# WHY: Test stability of the weight-only merge inference across summaries and hidden-unit subsets.
import numpy as np
from scipy.stats import trim_mean
from itertools import product
a=np.load("/work/head.npz"); U=a["fc1_w"]; V=a["fc2_w"]
groups=[[0,5,6,9],[1,2,7,10],[3,4,8,11]]
targets=[t for t in product(*[[-1]+g for g in groups]) if t!=(-1,-1,-1)]
D=np.stack([sum((4*V[t]-V[g].sum(0) if t>=0 else np.zeros(128))
                for g,t in zip(groups,ts)) for ts in targets],axis=1)
C=np.stack([np.ones(128),U.std(1),V.std(0),V.mean(0)],axis=1)
def correlations(y,idx,transform="linear"):
    X=D[idx].copy()
    if transform!="linear":
        X=np.tanh(X/float(transform))
    c=C[idx]; q=np.linalg.qr(c,mode="reduced")[0]
    yr=y[idx]-q@(q.T@y[idx])
    X=X-q@(q.T@X)
    return (yr@X)/(np.linalg.norm(yr)*np.linalg.norm(X,axis=0))
summaries={"mean":U.mean(1),"median":np.median(U,axis=1),
           "trimmed10":trim_mean(U,.1,axis=1),
           "trimmed20":trim_mean(U,.2,axis=1),
           "midquartile":np.quantile(U,[.25,.75],axis=1).mean(0)}
for name,y in summaries.items():
    for transform in ["linear",.1,.2,.4,.8]:
        co=correlations(y,np.arange(128),transform)
        ix=np.argsort(co)[::-1][:3]
        print(name,transform,[(targets[i],round(co[i],4)) for i in ix])
print("\nSubsets using row mean and linear contrasts:")
subsets={
    "all":np.arange(128),
    "exclude most negative fc1 means":np.where(U.mean(1)>-.015)[0],
    "upper 3/4 fc1 std":np.where(U.std(1)>np.quantile(U.std(1),.25))[0],
    "lower 3/4 fc1 std":np.where(U.std(1)<np.quantile(U.std(1),.75))[0],
    "even hidden units":np.arange(0,128,2),
    "odd hidden units":np.arange(1,128,2)}
for name,idx in subsets.items():
    co=correlations(U.mean(1),idx)
    ix=np.argsort(co)[::-1][:5]
    print(name,len(idx),[(targets[i],round(co[i],4)) for i in ix])
rng=np.random.default_rng(18481)
counts=np.zeros(len(targets),dtype=int)
for k in range(1500):
    idx=rng.integers(0,128,128)
    counts[np.argmax(correlations(U.mean(1),idx))]+=1
print("\nHidden-unit bootstrap winners (a stability measure, not calibrated probabilities):")
for i in np.argsort(counts)[::-1][:12]:
    print(targets[i],counts[i])
print("\nfc2 mean + 5*(variance - uniform-initialization variance):")
print(np.round(V.mean(1)+5*(V.var(1)-1/(3*128)),5))
