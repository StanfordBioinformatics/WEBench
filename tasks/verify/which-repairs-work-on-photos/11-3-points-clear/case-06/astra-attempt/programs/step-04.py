# WHY: Identify algebraic mechanisms behind candidate edits through weight decompositions and weight-to-weight least squares.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
z=np.load("/work/head_analysis.npz")
A,B,D1,D2=[z[k] for k in ("A","B","D1","D2")]
u,s,v=np.linalg.svd(A,full_matrices=False)
print("A singular values:",s[:15])
print("B singular values:",np.linalg.svd(B,compute_uv=False))
for j in [0,1,2,3,4,5,8,9]:
    uj,sj,vj=np.linalg.svd(D1[j],full_matrices=False)
    l=uj[:,0]; r=vj[0]
    print("\ncandidate",j,"leading d1")
    print("cosine to A left SVs",l@u[:,:8], "right SVs",r@v[:8].T)
    print("cosines to uniform, source column/row means:",
          l.sum()/np.sqrt(128),r.sum()/np.sqrt(129),
          np.dot(l,A.mean(axis=1))/np.linalg.norm(A.mean(axis=1)),
          np.dot(r,A.mean(axis=0))/np.linalg.norm(A.mean(axis=0)))
    print("u min,max,mean,std:",l.min(),l.max(),l.mean(),l.std())
    print("v min,max,mean,std,last:",r.min(),r.max(),r.mean(),r.std(),r[-1])
    print("u top indices:",np.argsort(abs(l))[-12:])
    print("v top indices:",np.argsort(abs(r))[-12:])
    # Regress weight tensors only: output-row transformations of source B.
    R=(B+D2[j])@np.linalg.pinv(B)
    print("B row-transform residual:",np.linalg.norm(B+D2[j]-R@B))
    if j in [2,9]:
        print("B row-transform:\n",R)
print("\nD1 7/8 factor:",np.vdot(D1[7],D1[8])/np.vdot(D1[8],D1[8]))
print("D2 7/8 factor excluding bias:",np.vdot(D2[7,:,:-1],D2[8,:,:-1])/np.vdot(D2[8,:,:-1],D2[8,:,:-1]))
print("D2 4 vs6 per-row distances:",np.linalg.norm(D2[4]-D2[6],axis=1))
for j in [4,6]:
    C=B+D2[j]
    print("candidate",j,"pairwise output-row distances:\n",np.linalg.norm(C[:,None,:]-C[None,:,:],axis=2))
