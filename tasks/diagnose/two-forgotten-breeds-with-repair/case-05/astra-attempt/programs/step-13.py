# WHY: Assess robustness of the weight-only pair model to row scaling and outliers, without network evaluation.
import numpy as np
from scipy.optimize import lsq_linear
from itertools import combinations
z=np.load("/work/original.npz"); q=np.load("/work/padding_contractions.npz")
b=z["conv5_b"]; t=q["S5"].sum(axis=1); E=q["E"]
un=np.linalg.norm(z["conv5_w"].reshape(128,-1),axis=1)
pairs=list(combinations(range(12),2))
for mode,raw in [("linear",E),("positive",np.maximum(E,0))]:
    d=raw-raw.mean(axis=1,keepdims=True)
    d/=np.linalg.norm(d,axis=1,keepdims=True)
    for scale_label,scale in [("uniform",np.ones(128)),("rownorm",un/un.mean())]:
        for loss in ["squared","huber"]:
            arr=[]
            for pair in pairs:
                A=np.column_stack([np.ones(128),-t,-d[pair[0]],-d[pair[1]]])
                robust=np.ones(128)
                for it in range(1 if loss=="squared" else 12):
                    sw=np.sqrt(robust)/scale
                    sol=lsq_linear(A*sw[:,None],b*sw,bounds=([-np.inf,.25,0,0],[np.inf,1.2,np.inf,np.inf]))
                    rr=(A@sol.x-b)/scale
                    robust=np.minimum(1,.35/(np.abs(rr)+1e-12))
                err=np.sum(rr*rr) if loss=="squared" else np.sum(np.where(abs(rr)<=.35,rr*rr, .7*abs(rr)-.35**2))
                arr.append((float(err),pair,sol.x))
            print(mode,scale_label,loss,[(p,round(err,4),np.round(x,3).tolist()) for err,p,x in sorted(arr,key=lambda a:a[0])[:6]])
# Fixed-fold cross-validation of the same tensor relation.
rng=np.random.default_rng(2026)
order=rng.permutation(128)
folds=np.array_split(order,8)
for mode,raw in [("linear",E),("positive",np.maximum(E,0))]:
    d=raw-raw.mean(axis=1,keepdims=True)
    d/=np.linalg.norm(d,axis=1,keepdims=True)
    arr=[]
    for pair in pairs:
        A=np.column_stack([np.ones(128),-t,-d[pair[0]],-d[pair[1]]])
        error=0.
        for test in folds:
            train=np.setdiff1d(np.arange(128),test)
            sol=lsq_linear(A[train],b[train],bounds=([-np.inf,.25,0,0],[np.inf,1.2,np.inf,np.inf]))
            error+=np.sum((A[test]@sol.x-b[test])**2)
        arr.append((float(error),pair))
    print("weight-row CV",mode,sorted(arr)[:10])
