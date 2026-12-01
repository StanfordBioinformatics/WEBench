# WHY: Use weight-only spectral projections to separate pre-existing head structure from shared weight shifts.
import numpy as np, itertools
z=np.load("/work/weights.npz")
A=z["fc2_w"]; F=z["fc1_w"]
m=F.mean(1); one=np.ones(128)
Fc=F-m[:,None]
U,s,Vt=np.linalg.svd(Fc,full_matrices=False)
np.savez("/work/head_svd.npz",U=U,s=s,Vt=Vt)
np.set_printoptions(precision=5,suppress=True,linewidth=190)
print("Centered fc1 singular values:",s[:40])
groups=[[0,1,3,6],[2,7,8,10],[4,5,9,11]]
hyp=[]
for ts in itertools.product(*[[None]+g for g in groups]):
    if all(t is None for t in ts):continue
    d=sum((4*A[t]-A[g].sum(0) if t is not None else np.zeros(128)) for g,t in zip(groups,ts))
    hyp.append((ts,d,np.sign(d)))
for k in [0,1,2,3,4,6,8,10,12,16,20,24,32]:
    Q=U[:,:k]
    v=one-Q@(Q.T@one)
    print("k",k,"retained common norm",np.linalg.norm(v),"fc2 adjusted means",A@v/(one@v))
    r=m-Q@(Q.T@m)
    scores=[]
    for ts,d,sg in hyp:
        sg=sg-Q@(Q.T@sg)
        scores.append((float(r@sg/max(np.linalg.norm(sg)*np.linalg.norm(r),1e-15)),ts))
    print("  fc1 top sign contrasts",sorted(scores,key=lambda x:x[0],reverse=True)[:4])
    print("  A6 B7:", [(ts,round(sc,4)) for sc,ts in scores if ts[:2]==(6,7)])
