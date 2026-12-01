# WHY: Identify algebraic edit mechanisms, proportional relationships, and isolated bias damage.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=170)
F=np.load("/work/heads.npz")
A,B=F["A"],F["B"]
ds={k:[F[f"D{j}_{k}"] for j in range(10)] for k in [1,2]}
for k,pairs in [(1,[(0,8),(3,8),(2,1),(5,4)]),(2,[(0,8),(3,8),(2,1),(5,4)])]:
    print("Layer",k)
    for i,j in pairs:
        x,y=ds[k][i],ds[k][j]
        scale=np.vdot(x,y)/np.vdot(y,y)
        diff=x-scale*y
        print((i,j),"scale",scale,"residual",np.linalg.norm(diff),"weight residual",np.linalg.norm(diff[:,:-1]),"bias residual",diff[:,-1])
for j in range(10):
    d1,d2=ds[1][j],ds[2][j]
    u,s,v=np.linalg.svd(d1,full_matrices=False)
    # Projection and coordinate summaries of weight directions, not activations.
    print("\nCandidate",j)
    print("fc1 top right:", "bias",v[0,-1],"mean/std",v[0,:-1].mean(),v[0,:-1].std(),
          "min/max",v[0,:-1].min(),v[0,:-1].max())
    print("fc1 top left: mean/std/min/max",u[:,0].mean(),u[:,0].std(),u[:,0].min(),u[:,0].max())
    print("fc1 bias edit norm",np.linalg.norm(d1[:,-1]),"mean/std",d1[:,-1].mean(),d1[:,-1].std())
    print("fc2 row means",d2[:,:-1].mean(axis=1))
    print("fc2 bias edits",d2[:,-1])
    # Algebraic least-squares relations among weight matrices are allowed.
    Q=np.linalg.lstsq(B.T,d2.T,rcond=None)[0].T
    res=d2-Q@B
    print("fc2 residual outside source row span",np.linalg.norm(res)/np.linalg.norm(d2))
    print("fc2 mixing diag",Q.diagonal(), "offdiag norm",np.linalg.norm(Q-np.diag(Q.diagonal())))
    np.savez(f"/work/relations{j}.npz",Q=Q,u=u[:,0],v=v[0])
