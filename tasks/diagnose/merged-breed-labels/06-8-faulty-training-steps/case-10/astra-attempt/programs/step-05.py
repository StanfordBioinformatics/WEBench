# WHY: Compare nonlinear, weight-derived merge-update directions with fc1 offsets after removing linear weight correlations.
import numpy as np,itertools
z=np.load("/work/weights_copy.npz"); A=z["fc1_w"]; B=z["fc2_w"]
groups=[[0,3,6,7],[1,2,5,11],[4,8,9,10]]
states=[]
for ids in itertools.product(range(5),repeat=3):
    if ids==(0,0,0):continue
    m=np.arange(12)
    for g,s in zip(groups,ids):
        if s:m[g]=g[s-1]
    states.append((tuple(-1 if s==0 else g[s-1] for g,s in zip(groups,ids)),m))
X=np.column_stack([np.ones(128),B.T])
Q=np.linalg.qr(X)[0]
R=np.eye(128)-Q@Q.T
r=A.mean(1); rr=R@r
print("raw / residual rowmean std",r.std(),rr.std())
from scipy.special import expit
Bc=B-B.mean(0)
for gating in ["none","sigmoid1","sigmoid2","positive","softmax"]:
    if gating=="none":G=np.ones_like(B)
    elif gating.startswith("sigmoid"):G=expit(Bc/Bc.std()*int(gating[-1]))
    elif gating=="positive":G=np.maximum(Bc/Bc.std()+.5,0)
    else:
        G=np.exp(Bc/Bc.std()); G/=G.sum(0,keepdims=True)
    for form in ["sign","rms16","rms64","linear"]:
        scores=[]
        for name,m in states:
            E=B[m]-B
            mu=(G*E).mean(0)
            if form=="sign":d=np.sign(mu)
            elif form=="linear":d=mu
            else:
                n=float(form[3:])
                var=np.maximum((G*E**2).mean(0)-mu**2,0)
                d=mu/np.sqrt(mu**2+var/n+1e-9)
            d=R@d
            score=np.dot(rr,d)/(np.linalg.norm(rr)*np.linalg.norm(d)) if np.linalg.norm(d)>1e-9 else 0
            amp=np.dot(rr,d)/(np.dot(d,d)+1e-12)
            scores.append((score,name,amp))
        print(gating,form,[(round(s,3),n,round(am,5)) for s,n,am in sorted(scores,reverse=True)[:7]])
np.savez("/work/candidates.npz",maps=np.array([m for n,m in states]),names=np.array([n for n,m in states]))
