# WHY: Characterize candidate edit mechanisms and exact algebraic relationships without evaluating any network.
import numpy as np
z=np.load("/work/head_analysis.npz")
A,B,D1,D2=[z[k] for k in ("A","B","D1","D2")]
np.set_printoptions(precision=4,suppress=True,linewidth=160)
print("source A bias",A[:,-1])
print("source A sv",np.linalg.svd(A,compute_uv=False)[:20])
print("source B sv",np.linalg.svd(B,compute_uv=False))
for j in range(10):
    print("\nCAND",j)
    print("D1 inner product A, bias norm, weight sum norm",
          np.vdot(D1[j],A),np.linalg.norm(D1[j,:,-1]),np.linalg.norm(D1[j,:,:-1].sum(axis=1)))
    print("D2 inner product B, bias norm",np.vdot(D2[j],B),np.linalg.norm(D2[j,:,-1]))
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    print("D1 v1 stats (min max mean std bias)", np.min(v[0,:-1]),np.max(v[0,:-1]),np.mean(v[0,:-1]),np.std(v[0,:-1]),v[0,-1])
    print("D1 col norms top8",sorted(enumerate(np.linalg.norm(D1[j],axis=0)),key=lambda x:-x[1])[:8])
    print("D1 row-sum vs A row-sum cos",np.dot(D1[j].sum(1),A.sum(1))/np.linalg.norm(D1[j].sum(1))/np.linalg.norm(A.sum(1)))
    print("D2 weight sv",np.linalg.svd(D2[j,:,:-1],compute_uv=False)[:5])
    print("D2 row-mean",D2[j,:,:-1].mean(axis=1))
    print("D2 bias change",D2[j,:,-1])
print("\nD1 4 / 7",np.vdot(D1[7],D1[4])/np.vdot(D1[7],D1[7]), "resid",np.linalg.norm(D1[4]-D1[7]*np.vdot(D1[7],D1[4])/np.vdot(D1[7],D1[7])))
print("D2 4 / 7",np.vdot(D2[7],D2[4])/np.vdot(D2[7],D2[7]), "resid",np.linalg.norm(D2[4]-D2[7]*np.vdot(D2[7],D2[4])/np.vdot(D2[7],D2[7])))
print("D2 1 - 3 bias",D2[1,:,-1]-D2[3,:,-1],"weights norm",np.linalg.norm(D2[1,:,:-1]-D2[3,:,:-1]))
for j,k in [(6,5),(8,2),(9,2),(9,4)]:
    print("Pair",j,k)
    for D in [D1,D2]:
        c=np.vdot(D[j],D[k])/np.vdot(D[k],D[k])
        E=D[j]-c*D[k]
        print("scale, resid, residual sv",c,np.linalg.norm(E),np.linalg.svd(E,compute_uv=False)[:15])
np.savez("/work/factor_analysis.npz", **{f"D{l}_{j}":d for l,Ds in [(1,D1),(2,D2)] for j,d in enumerate(Ds)})
