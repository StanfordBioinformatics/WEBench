# WHY: Test robustness of the weight-only diagnosis across summaries, analytic update directions, and hidden-unit resamples.
import numpy as np, itertools
from scipy.stats import trim_mean
a=np.asarray(W["fc1_w"]); v=np.asarray(W["fc2_w"])
groups=[[0,5,7,10],[1,2,8,11],[3,4,6,9]]
states=[s for s in itertools.product(*[[-1]+g for g in groups]) if s!=(-1,-1,-1)]
summaries={
    "row_mean":a.mean(1),
    "row_median":np.median(a,axis=1),
    "row_trimmed_mean":trim_mean(a,.2,axis=1),
}
def corr_scores(D,x):
    D=D-D.mean(1,keepdims=True); x=x-x.mean()
    return D@x/(np.linalg.norm(D,axis=1)*np.linalg.norm(x))
for mode in ["uniform","positive_source","soft_positive_source"]:
    contrasts={}
    for gi,g in enumerate(groups):
        for t in g:
            src=[j for j in g if j!=t]
            if mode=="uniform":
                weights=np.ones((3,128))
            elif mode=="positive_source":
                weights=np.maximum(v[src],0)
            else:
                weights=np.maximum(v[src]+.08,0)
            contrasts[gi,t]=(weights*(v[t]-v[src])).sum(0)
    D=np.array([sum((contrasts[gi,t] for gi,t in enumerate(s) if t>=0),start=np.zeros(128)) for s in states])
    for name,x in summaries.items():
        sc=corr_scores(D,x)
        ix=np.argsort(sc)[-5:][::-1]
        print(mode,name,[(states[k],round(float(sc[k]),4)) for k in ix])
    if mode=="uniform":
        rng=np.random.default_rng(2026)
        counts={}
        for _ in range(2000):
            ix=rng.integers(0,128,128)
            k=int(np.argmax(corr_scores(D[:,ix],summaries["row_mean"][ix])))
            counts[states[k]]=counts.get(states[k],0)+1
        print("Bootstrap best-rank counts:", sorted(counts.items(),key=lambda z:-z[1])[:12])
