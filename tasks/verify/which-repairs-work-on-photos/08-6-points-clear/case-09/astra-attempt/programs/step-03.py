# WHY: Identify algebraic scaling, shared subspaces, and group-specific edits using weights alone.
import numpy as np
d=np.load("/work/heads.npz")
A,B,D1,D2=[d[k] for k in ("A","B","D1","D2")]
np.set_printoptions(precision=5,suppress=True,linewidth=160)
groups=[[0,1,3,11],[2,4,8,10],[5,6,7,9]]
for i,j in [(0,8),(3,7),(3,6),(7,6),(5,1),(2,4),(0,7),(8,7),(9,5)]:
    print("\nPAIR",i,j)
    for name,D in [("D1",D1),("D2",D2)]:
        x,y=D[i],D[j]
        c=np.sum(x*y)/np.sum(x*x)
        E=y-c*x
        print(name,"scale",c,"residual norm",np.linalg.norm(E),
              "difference norm",np.linalg.norm(y-x))
        _,s,v=np.linalg.svd(x,full_matrices=False)
        r=np.count_nonzero(s>1e-7)
        P=v[:r].T@v[:r]
        print(" right subspace outside",np.linalg.norm(y-y@P))
        if name=="D2":
            print("row scales",np.sum(x*y,axis=1)/np.sum(x*x,axis=1))
            print("row scale residuals",np.linalg.norm(y-x*(np.sum(x*y,axis=1)/np.sum(x*x,axis=1))[:,None],axis=1))
for j in range(10):
    X,Y=A+D1[j],B+D2[j]
    print("\nCAND",j)
    print("D2 group norms", [np.linalg.norm(D2[j,g,:]) for g in groups])
    print("D2 group weight means", [np.mean(D2[j,g,:-1],axis=0)[:8].round(4).tolist() for g in groups])
    print("head1 row mean min,quantiles,max",np.quantile(X[:,:-1].mean(axis=1),[0,.1,.25,.5,.75,.9,1]))
    print("head1 row sum sign counts",np.count_nonzero(X[:,:-1].mean(axis=1)>0),
          "all-neg-row",np.count_nonzero(np.all(X<=0,axis=1)))
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    print("D1 top right cos uniform",v[:3,:-1].sum(axis=1)/np.sqrt(128))
    print("D1 top right bias",v[:3,-1])
    print("D1 top right cosine source rowmeans",
          v[:3,:-1]@A[:,:-1].mean(axis=0)/np.linalg.norm(A[:,:-1].mean(axis=0)))
    print("D1 top left cos fc1 rowmean", u[:,:3].T@A[:,:-1].mean(axis=1)/np.linalg.norm(A[:,:-1].mean(axis=1)))
