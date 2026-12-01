# WHY: Decompose a conv2 weight anomaly into weight-derived class directions; the objective contains only supplied weights.
import numpy as np
from scipy.optimize import nnls
from itertools import combinations
z=np.load("/work/weights.npz");az=np.load("/work/alignment.npz")
A={l:az[f"A{l}"] for l in range(1,7)}
C=z["fc2_w"]-z["fc2_w"].mean(0)
wf=z["conv2_w"].reshape(64,-1)
n=np.linalg.norm(wf,axis=1);m=wf.mean(1);b=z["conv2_b"]
X=np.column_stack([np.ones(64),n,b])
res=-(m-X@np.linalg.lstsq(X,m,rcond=None)[0]);res/=res.std()
q=-m/n;q=(q-np.median(q))/(1.4826*np.median(abs(q-np.median(q))))
descs={"mean_residual":res, "residual_tail":np.maximum(res-1,0),
       "scaled_mean":q, "scaled_tail":np.maximum(q-1,0)}
triples=list(combinations(range(16),3))
for mode in ["linear","guided","contrast"]:
    d=C@z["fc1_w"]
    for l in [6,5,4,3]:
        if mode!="linear":
            d=np.maximum(d,0)
            if mode=="contrast":d-=d.mean(0)
        d/=np.linalg.norm(d,axis=1,keepdims=True)
        d=d@((np.eye(96)+.5*A[4]) if l==4 else A[l])
    d-=d.mean(0,keepdims=True)
    d/=np.linalg.norm(d,axis=1,keepdims=True)
    for key,r0 in descs.items():
        r=r0-r0.mean()
        r/=np.linalg.norm(r)
        scores=[]
        for tri in triples:
            coeff,err=nnls(d[list(tri)].T,r)
            scores.append((err,tri,coeff))
        scores.sort(key=lambda t:t[0])
        print("\n",mode,key)
        for err,tri,coeff in scores[:5]:
            print(tri,"residual",round(float(err),4),"coeff",np.round(coeff,3))
        counts=np.zeros(16,dtype=int)
        for _,tri,_ in scores[:20]:counts[list(tri)]+=1
        print("Top20 set participation",counts)
