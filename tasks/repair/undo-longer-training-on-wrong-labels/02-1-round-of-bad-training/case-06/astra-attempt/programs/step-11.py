# WHY: Quantify per-class residual weight offsets and their noise scale; use intact-label contrasts as controls for the proposed output repair.
import numpy as np
D=np.load("/work/source_weights.npz")
A=D["fc1_w"];B=D["fc2_w"]; n=128
P=np.eye(n)-np.ones((n,n))/n
u,s,vh=np.linalg.svd(A@P,full_matrices=False)
np.set_printoptions(precision=6,suppress=True,linewidth=180)
keep=[4,5,9,11]; rem=[0,3,6,7,8,10]; rec=[1,2]
for r in [4,6,8,10,12,16]:
    w=np.ones(n)-u[:,:r]@(u[:,:r].T@np.ones(n));w/=w.sum()
    d=B@w
    print("rank",r,"row residual offsets",d)
    print(" relative keep",d-d[keep].mean())
    print(" role mean/std",[(g,d[g].mean(),d[g].std()) for g in [rem,rec,keep]])
    print(" w norm / simple mean norm",np.linalg.norm(w)*np.sqrt(n))
# Smooth residual estimates use the actual learned singular strength.
for tau in [1,2,4]:
    wt=1/(1+tau*np.maximum(s*s-.7,0))
    w=u@(wt*(u.T@np.ones(n)));w/=w.sum()
    d=B@w
    print("smooth",tau,"relative keep",d-d[keep].mean())
# Measure residual output variance relative to initialization scale (uniform ±1/sqrt(128)).
for r in [4,6,8,12]:
    R=np.eye(n)-u[:,:r]@u[:,:r].T
    C=B-B.mean(0,keepdims=True)
    C=C-(C@np.ones(n)/n)[:,None]
    print("residual row RMS rank",r,np.sqrt(np.sum((C@R)**2,axis=1)/(n-r)))
