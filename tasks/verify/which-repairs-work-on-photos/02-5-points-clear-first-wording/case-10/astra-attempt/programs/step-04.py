# WHY: Identify weight-space mechanisms, including spectral edits, scaled families, and added damage.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
base=np.load("/work/base_heads.npz")
A,B=base["A"],base["B"]
H=[dict(np.load(f"/work/head{j}.npz")) for j in range(10)]
print("base A sv",np.linalg.svd(A,compute_uv=False)[:20])
print("base B sv",np.linalg.svd(B,compute_uv=False))
print("A means per axis summaries",A[:,:-1].mean(),A[:,:-1].std(),
      np.quantile(A[:,:-1].mean(axis=1),[0,.1,.5,.9,1]),
      np.quantile(A[:,:-1].mean(axis=0),[0,.1,.5,.9,1]))
for j,h in enumerate(H):
    print("\n",j)
    for k,baseM in [("D1",A),("D2",B)]:
        D=h[k]
        u,s,v=np.linalg.svd(D,full_matrices=False)
        print(k,"base cos",np.vdot(D,baseM)/np.linalg.norm(D)/np.linalg.norm(baseM),
              "base projection onto edit axes",np.round(np.diag(u.T@baseM@v.T)[:12],4),
              "U/V top alignment",
              np.round(np.linalg.norm(u[:,:1].T@baseM),4),
              np.round(np.linalg.norm(baseM@v[:1,:].T),4))
        print(k,"entry quantiles",np.quantile(D,[0,.01,.1,.5,.9,.99,1]))
for i,j in [(0,3),(7,1),(2,6),(8,4),(8,5),(4,5)]:
    print("\nPAIR",i,j)
    for k in ["D1","D2"]:
        X,Y=H[i][k],H[j][k]
        a=np.vdot(X,Y)/np.vdot(Y,Y)
        R=X-a*Y
        print(k,"scale",a,"residual",np.linalg.norm(R),"residual sv",np.linalg.svd(R,compute_uv=False)[:12])
        if k=="D2":
            print("residual per row norms",np.linalg.norm(R,axis=1))
            print("residual biases",R[:,-1])
