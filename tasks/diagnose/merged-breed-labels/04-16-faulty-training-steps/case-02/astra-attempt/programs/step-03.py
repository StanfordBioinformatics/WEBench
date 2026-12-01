# WHY: Rank the allowed label maps by algebraic alignment of head weight tensors,
# not by network outputs or activations.
import numpy as np, itertools
d=np.load("/work/head.npz"); A=d["fc1_w"]; V=d["fc2_w"]; b=d["fc1_b"]
groups=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]
r=A.mean(1)
def corr(x,y):
    return np.corrcoef(x,y)[0,1]
print("fc1 row-location correlations with fc2 rows")
stats={"mean":r,"median":np.median(A,axis=1),
       "q25":np.quantile(A,.25,axis=1),"q75":np.quantile(A,.75,axis=1),
       "bias":b}
for name,z in stats.items():
    print(name, np.round([corr(z,v) for v in V],3))
rows=[]
for states in itertools.product(*[[-1]+g for g in groups]):
    if states==(-1,-1,-1): continue
    s=np.zeros(12)
    for g,t in zip(groups,states):
        if t!=-1:
            s[g]=-1
            s[t]=3
    z=s@V
    rows.append((corr(r,z),states,corr(np.median(A,axis=1),z),corr(b,z)))
for row in sorted(rows,reverse=True)[:25]:
    print(row)
print("fc1 mean quartiles by largest fc2 weight class")
for c in range(12):
    ix=V.argmax(0)==c
    print(c,int(ix.sum()),np.round(np.quantile(r[ix],[0,.25,.5,.75,1]),4) if ix.any() else [])
np.savez("/work/alignment.npz",
         states=np.array([x[1] for x in rows]), scores=np.array([x[0] for x in rows]))
