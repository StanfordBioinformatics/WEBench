# WHY: Compare weight tails and layer-to-layer alignment using only the supplied weights.
import numpy as np
H=np.load("/work/head.npz"); A=H["A"]; a=H["a"]; B=H["B"]; b=H["b"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for label, ids in [
    ("all",np.arange(128)),
    ("fc1 norm > .7",np.flatnonzero(np.linalg.norm(A,axis=1)>.7)),
    ("fc1 mean > 0",np.flatnonzero(A.mean(1)>0)),
    ("fc1 norm > .7 and mean > 0",np.flatnonzero((np.linalg.norm(A,axis=1)>.7)&(A.mean(1)>0))),
    ("fc1 mean < -.015",np.flatnonzero(A.mean(1)<-.015))]:
    s=np.sort(B[:,ids],axis=1)
    print(label,"n=",len(ids))
    print("row: mean, top-5 mean, max, bottom-5 mean")
    print(np.column_stack([s.mean(1),s[:,-5:].mean(1),s[:,-1],s[:,:5].mean(1)]))
print("Top 6 fc2 weights: class, hidden indices, weights, fc1 row means/norms")
for j in range(12):
    ids=np.argsort(B[j])[-6:]
    print(j,ids,B[j,ids],A.mean(1)[ids],np.linalg.norm(A,axis=1)[ids])
U,s,Vt=np.linalg.svd(A,full_matrices=False)
print("fc1 singular values",s[:24])
for r in [4,8,12,20,40]:
    # Orthogonal projection of fc2 weight rows onto leading fc1 left-singular directions.
    P=(B@U[:,:r])@U[:,:r].T
    print("rank",r,"projected mean / residual mean / residual std")
    print(np.column_stack([P.mean(1),(B-P).mean(1),(B-P).std(1)]))
