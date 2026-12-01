# WHY: Decompose candidate differences into row permutations, scalar edits, and source spectral components.
import numpy as np
from scipy.optimize import linear_sum_assignment
z=np.load("/work/weight_analysis.npz")
A,B,D1,D2=[z[k] for k in ["A","B","D1","D2"]]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for p,q in [(0,4),(5,7),(2,6),(2,9),(3,8)]:
    print("\nPAIR",p,q)
    for name,Ds in [("D1",D1),("D2",D2)]:
        s=np.vdot(Ds[q],Ds[p])/np.vdot(Ds[q],Ds[q])
        print(name,"scale p/q",s,"residual",np.linalg.norm(Ds[p]-s*Ds[q]))
    for r in range(12):
        x,y=D2[p,r],D2[q,r]
        s=np.vdot(y[:-1],x[:-1])/np.vdot(y[:-1],y[:-1])
        print("row",r,"scale",round(s,5),"weight residual",round(np.linalg.norm(x[:-1]-s*y[:-1]),7),
              "bias residual",round(x[-1]-s*y[-1],5))
    E,F=B+D2[p],B+D2[q]
    dist=np.linalg.norm(E[:,None,:]-F[None,:,:],axis=2)
    rr,cc=linear_sum_assignment(dist)
    print("best row assignment",cc,"dist",dist[rr,cc])
    print("difference svals",np.linalg.svd(E-F,compute_uv=False))
for q,X in [("A",A),("A weights",A[:,:128]),("B",B),("B weights",B[:,:128])]:
    u,s,v=np.linalg.svd(X,full_matrices=False)
    print("\nsource",q,"top svals",s[:15])
    for j,Ds in enumerate(D1 if q.startswith("A") else D2):
        if X.shape[1]==128: Ds=Ds[:,:128]
        T=(u[:,:1]*s[:1])@v[:1]
        k=np.vdot(T,Ds)/np.vdot(T,T)
        if j in [1,2,3,6,8,9]:
            print(j,"top-mode scalar",k,"residual",np.linalg.norm(Ds-k*T),
                  "alignment with source",np.vdot(Ds,X)/np.linalg.norm(Ds)/np.linalg.norm(X))
