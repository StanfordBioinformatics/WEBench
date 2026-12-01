# WHY: Check whether the weight-only diagnosis survives bounded Adam-like shifts and robust fc1 row summaries, then save the inferred mapping.
import numpy as np,itertools
D=np.load("/work/head.npz")
A,a,V,b=[D[k] for k in ("A","a","V","b")]
groups=[[0,3,6,9],[1,2,7,8],[4,5,10,11]]
states=[s for s in itertools.product(*[[-1]+g for g in groups]) if s!=(-1,-1,-1)]
directions=[]
for s in states:
    d=np.zeros(12)
    for g,t in zip(groups,s):
        if t!=-1:
            d[g]-=1
            d[t]+=4
    directions.append(d@V)
B=np.column_stack([np.ones(128),a])
Q=np.linalg.qr(B)[0]
summaries={
    "mean":A.mean(1),
    "midquartiles":(np.quantile(A,.25,axis=1)+np.quantile(A,.75,axis=1))/2,
    "middeciles":(np.quantile(A,.1,axis=1)+np.quantile(A,.9,axis=1))/2,
}
for name,y in summaries.items():
    yr=y-Q@(Q.T@y)
    for scale in [np.inf,1.,.5,.25]:
        ranking=[]
        for s,d in zip(states,directions):
            z=d if np.isinf(scale) else np.tanh(d/scale)
            z=z-Q@(Q.T@z)
            amp=max(0.,float(z@yr/(z@z)))
            r=yr-amp*z
            ranking.append((float(r@r),s,amp))
        ranking.sort()
        print(name,"scale",scale,"top three",ranking[:3])
labels=np.array([6,1,1,6,4,5,6,1,1,6,10,11])
M=np.zeros((12,12),dtype=np.float64)
M[np.arange(12),labels]=1.
np.savez("/work/answer.npz",M=M)
print("Saved /work/answer.npz")
print("class-to-label:",labels.tolist())
