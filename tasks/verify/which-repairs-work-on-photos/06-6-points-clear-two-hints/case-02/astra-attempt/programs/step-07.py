# WHY: Measure class-specific row-mean imbalance and weight structure; no inputs or activations are evaluated.
import numpy as np
np.set_printoptions(precision=6,suppress=True,linewidth=180)
Z=np.load("/work/head_edits.npz")
A,B=Z["A"],Z["B"]
groups=[[2,3,8,10],[0,1,7,4],[5,9,11,6]]
merged=[4,6,10]
other=[i for i in range(12) if i not in merged]
c=np.zeros(12); c[merged]=1/3; c[other]=-1/9
print("j: ||fc1 bias||, fc1 bias mean, ||fc1 means||, fc2 merged-other mean gap, ||centered fc2 means||, ||fc2 bias centered||")
for j in [-1]+list(range(10)):
    A1=A if j<0 else A+Z[f"D1_{j}"]
    B1=B if j<0 else B+Z[f"D2_{j}"]
    bm=B1[:,:-1].mean(1)
    print(j, np.round([np.linalg.norm(A1[:,-1]),A1[:,-1].mean(),
                       np.linalg.norm(A1[:,:-1].mean(1)),c@bm,np.linalg.norm(bm-bm.mean()),
                       np.linalg.norm(B1[:,-1]-B1[:,-1].mean())],6))
    print(" group mean gaps",[(B1[g[-1],:-1].mean()-B1[g[:-1],:-1].mean()) for g in groups])
print("\nfc1 mean-step alignments to source fc2 class directions")
directions={"merged":B[:,:-1].T@c,"total":B[:,:-1].mean(0),
            "bias":A[:,-1],"source_mean":A[:,:-1].mean(1)}
for j in range(10):
    m=Z[f"D1_{j}"][:,:-1].mean(1)
    print(j,{name:round(float(m@d/(np.linalg.norm(m)*np.linalg.norm(d))),5) for name,d in directions.items()})
print("\nEdit supports and right direction positivity")
for j in range(10):
    E=Z[f"D1_{j}"]; u,s,v=np.linalg.svd(E,full_matrices=False)
    q=v[0,:-1]*np.sign(v[0,:-1].sum())
    print(j,"zero rows",np.flatnonzero(np.linalg.norm(E,axis=1)<1e-12).tolist(),
          "right negative mass fraction",np.sum(np.minimum(q,0)**2)/np.sum(q**2))
print("\nSource rowmean/bias correlation",np.corrcoef(A[:,:-1].mean(1),A[:,-1])[0,1])
print("Source fc1 bias mean/std",A[:,-1].mean(),A[:,-1].std())
print("Candidate centered output-row distances (average within groups vs across groups)")
for j in [-1]+list(range(10)):
    T=B if j<0 else B+Z[f"D2_{j}"]
    X=T[:,:-1]-T[:,:-1].mean(1)[:,None]
    dist=np.linalg.norm(X[:,None,:]-X[None,:,:],axis=2)
    within=[];across=[]
    groupid={i:k for k,g in enumerate(groups) for i in g}
    for a in range(12):
        for b in range(a):
            (within if groupid[a]==groupid[b] else across).append(dist[a,b])
    print(j,np.mean(within),np.mean(across))
