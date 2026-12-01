# WHY: Decompose candidate edits into class-row transformations and common weight directions; inspect perturbations algebraically.
import numpy as np
z=np.load("/work/head_analysis.npz")
A,B,D1,D2=[z[k] for k in ("A","B","D1","D2")]
np.set_printoptions(precision=6,suppress=True,linewidth=190)
groups=[[0,1,3,11],[2,6,8,10],[4,5,7,9]]
absent=[1,2,3,4,5,6,9,10,11]; keep=[0,7,8]
for j in [3,4,5,6,7,8]:
    d=D2[j]
    print("\nCAND",j,"bias edits",d[:,-1])
    print("group singular values",[np.linalg.svd(d[g],compute_uv=False) for g in groups])
    print("absent sv",np.linalg.svd(d[absent],compute_uv=False))
    print("row constant weight fraction",np.linalg.norm(d[:,:-1].mean(1)*np.sqrt(128))/np.linalg.norm(d[:,:-1]))
    # Fit an arbitrary output-row transformation plus two constant-coordinate directions.
    extra=np.zeros((2,129));extra[0,:128]=1;extra[1,128]=1
    X=np.concatenate((B,extra),axis=0)
    mix=d@np.linalg.pinv(X)
    print("D2 row-transform+constant residual",np.linalg.norm(d-mix@X))
    if j in [6,8]:
        print("D2 mixing\n",mix)
        print("pairwise absent edit cos\n",np.round(d[absent]@d[absent].T/np.outer(np.linalg.norm(d[absent],axis=1),np.linalg.norm(d[absent],axis=1)),5))
for x,y in [(1,4),(3,4),(5,7)]:
    e=D1[x]-D1[y]
    print("\nD1 perturbation",x,y,"sv",np.linalg.svd(e,compute_uv=False)[:20])
    u,s,v=np.linalg.svd(D1[y],full_matrices=False)
    print("proj norms onto base U,V",np.linalg.norm(u[:,0]@e),np.linalg.norm(e@v[0]),"inner",np.vdot(e,D1[y]))
    print("row norms top", sorted(enumerate(np.linalg.norm(e,axis=1)),key=lambda p:-p[1])[:16])
    print("column norms top", sorted(enumerate(np.linalg.norm(e,axis=0)),key=lambda p:-p[1])[:16])
