# WHY: Compare analytically specified merge-update directions under several weight-only selectivity and drift assumptions.
import numpy as np
from scipy.special import expit
z=np.load("/work/weights.npz")
A=z["fc1_w"]; B=z["fc2_w"]; a=z["fc1_b"]
groups=[[0,5,7,10],[1,2,8,11],[3,4,6,9]]
choices=np.load("/work/candidate_directions.npz")["choices"]
r=A.mean(1)
X=np.column_stack([np.ones(128),a,A.std(1),B.mean(0),
                  np.linalg.norm(B-B.mean(0),axis=0),B.max(0)])
def resid(v):
    return v-X@np.linalg.lstsq(X,v,rcond=None)[0]
rr=resid(r)
results=[]
for temp in [np.inf,.2,.1,.05]:
    for floor in [0,.5]:
        if np.isinf(temp) and floor==.5: continue
        for drift in [0,.004,.008]:
            D=[]
            for ch in choices:
                BB=B.copy()
                for g,t in zip(groups,ch):
                    if t>=0:
                        BB[g]+=drift
                        BB[t]-=2*drift
                gate=np.ones_like(BB) if np.isinf(temp) else floor+(1-floor)*expit((BB-BB.mean(0))/temp)
                d=np.zeros(128)
                for g,t in zip(groups,ch):
                    if t>=0:
                        d+=sum((gate[c]*(BB[t]-BB[c]) for c in g if c!=t),start=np.zeros(128))
                D.append(d)
            D=np.array(D).T
            for scale in [.05,.1,.2]:
                T=resid(np.tanh(D/scale))
                score=rr@T/(np.linalg.norm(rr)*np.linalg.norm(T,axis=0))
                results.append(score)
                order=np.argsort(score)[::-1]
                if scale==.1:
                    print("temp/floor/drift",temp,floor,drift,
                          [(tuple(choices[i]),round(score[i],3)) for i in order[:3]])
R=np.stack(results)
wins=np.bincount(R.argmax(1),minlength=len(choices))
ranks=np.argsort(np.argsort(-R,axis=1),axis=1)+1
print("\nBest by mean rank:")
for i in np.argsort(ranks.mean(0))[:12]:
    print(tuple(choices[i]),"wins",wins[i],"mean rank",round(ranks[:,i].mean(),2),
          "score range",np.round([R[:,i].min(),R[:,i].max()],3))
print("\nOutput scale-normalized upper quantile:")
print(np.round(np.quantile(B,.9,axis=1)/B.std(1),4))
np.savez("/work/selectivity_scores.npz",choices=choices,scores=R)
