# WHY: Assess robustness of the weight-only pair attribution to gradient-template scaling.
import numpy as np
from itertools import combinations
from scipy.optimize import lsq_linear
from collections import Counter
Z=np.load("/work/source_weights.npz"); T=np.load("/work/positive_path_templates.npz")
A=Z["conv5_w"].reshape(128,-1); b=Z["conv5_b"]; m=A.mean(1)
C6=Z["conv6_w"]
scales={
"none":np.ones(128),
"row_norm":np.linalg.norm(A,axis=1),
"inverse_row_norm":1/np.linalg.norm(A,axis=1),
"conv6_column_norm":np.sqrt(np.sum(C6*C6,axis=(0,2,3))),
"inverse_conv6_column_norm":1/np.sqrt(np.sum(C6*C6,axis=(0,2,3)))}
pairs=list(combinations(range(12),2))
records=[]; winners=Counter()
for key in ["centered_g60_g50","centered_g60_g51","posraw_g60_g50","posraw_g61_g51"]:
    for power in [0,.25,.5,1,2]:
        Q=T[key]; Q=np.sign(Q)*(np.abs(Q)**power)
        if power==0: Q=np.sign(T[key])
        for sname,s in scales.items():
            P=Q*s[None,:]; P/=np.linalg.norm(P,axis=1,keepdims=True)
            base=np.column_stack([np.ones(128),b])
            R=np.eye(128)-base@np.linalg.pinv(base)
            target=R@m; Xall=R@P.T
            rankings=[]
            for pair in pairs:
                X=Xall[:,pair]
                c=lsq_linear(X,target,bounds=(-np.inf,0),tol=1e-9).x
                err=np.linalg.norm(X@c-target)
                rankings.append((err,pair,c))
            rankings.sort(key=lambda t:t[0])
            e,p,c=rankings[0]
            winners[p]+=1
            records.append((e,key,power,sname,p,c))
print("Winner counts over 100 parameter-template variants:",winners)
for e,key,power,sname,p,c in sorted(records,key=lambda t:t[0])[:20]:
    print(key,power,sname,p,"residual",round(e,6),"coefficients",np.round(c,5))
print("Per-template best across scales/powers")
for key in ["centered_g60_g50","centered_g60_g51","posraw_g60_g50","posraw_g61_g51"]:
    rr=sorted([r for r in records if r[1]==key],key=lambda t:t[0])
    print(key,rr[0])
