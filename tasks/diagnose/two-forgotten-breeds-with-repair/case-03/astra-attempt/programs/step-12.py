# WHY: Assess stability of a weight-only class-template decomposition.
# Resampling is over tensor coordinates, not images or network behavior.
import numpy as np
from scipy.optimize import nnls, least_squares
from itertools import combinations
S=np.load("/work/bias_relationships.npz"); r=S["residual_0.1_0.15"]
raw=np.load("/work/raw_class_templates.npz")
pairs=list(combinations(range(12),2))
for key in ["signed","headpos","headpos_p_pos","softgates"]:
    T=np.maximum(raw[key],0)
    T/=np.linalg.norm(T,axis=1,keepdims=True)
    print(key)
    for scale in [.25,.5,1.]:
        out=[]
        for i,j in pairs:
            D=T[[i,j]].T
            init=nnls(D,-r)[0]
            sol=least_squares(lambda a:D@a+r,init+1e-9,bounds=(0,np.inf),
                              loss="soft_l1",f_scale=scale,max_nfev=100)
            out.append((sol.cost,i,j,sol.x))
        out.sort(key=lambda z:z[0])
        print(" robust scale",scale,[(round(e,3),i,j,np.round(a,2)) for e,i,j,a in out[:5]])
rng=np.random.default_rng(734)
T=np.maximum(raw["headpos"],0)
T/=np.linalg.norm(T,axis=1,keepdims=True)
counts={p:0 for p in pairs}
for it in range(500):
    ix=rng.integers(0,128,128)
    best=(np.inf,None)
    for pair in pairs:
        D=T[list(pair)][:,ix].T
        a,e=nnls(D,-r[ix])
        if e<best[0]: best=(e,pair)
    counts[best[1]]+=1
print("Channel-resampling selections; these are not correctness probabilities:")
print(sorted(counts.items(),key=lambda z:z[1],reverse=True)[:15])
