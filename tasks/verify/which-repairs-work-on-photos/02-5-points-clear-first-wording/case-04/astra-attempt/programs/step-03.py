# WHY: Identify edit provenance from precision, linear relations, and residual geometry; no network evaluation.
import numpy as np
np.set_printoptions(precision=6,suppress=True,linewidth=180)
z=np.load("/work/heads.npz")
A,B,D1,D2=[z[k] for k in ["A","B","D1","D2"]]
clean1=D1[4]/.6
clean2=D2[4]/.6
bad1diff=D2[1]-clean2
print("cand1 minus scaled cand4 D2: norm",np.linalg.norm(bad1diff),"largest entries")
inds=np.argsort(abs(bad1diff).ravel())[-8:]
print([(np.unravel_index(i,bad1diff.shape),bad1diff.ravel()[i]) for i in inds])
for d in [1,2]:
    base=clean1 if d==1 else clean2
    edits=D1 if d==1 else D2
    print("\nEDIT LAYER",d)
    for j in range(10):
        s=np.vdot(base,edits[j])/np.vdot(base,base)
        r=edits[j]-s*base
        print(j,"scale vs clean",s,"residual",np.linalg.norm(r),"residual mean/std",r.mean(),r.std())
print("\nFloat32 rounding residuals: RMS, max; exact float32 fraction")
for j,s in [(1,1),(4,.6),(2,.89),(3,.6),(0,.95),(9,2.46),(7,1),(8,1),(5,1)]:
    C=B+D2[j]/s
    if j==1: C[4,-1]-=5.925
    if j==7:
        C[4,-1]+=3;C[11,-1]+=3
    r=C-C.astype(np.float32).astype(np.float64)
    print(j,s,np.sqrt(np.mean(r*r)),np.max(abs(r)),np.mean(abs(r)<1e-13))
    if j in [1,2,4]:
        print("result B means",C[:,:128].mean(axis=1))
        print("result B norms",np.linalg.norm(C[:,:128],axis=1))
# Matrix-level analytic signatures.
m=A[:,:128].mean(axis=1)
for j in [5,6]:
    print("cand",j,"A row-mean removal coefficient",
          -np.vdot(D1[j,:,:128],np.outer(m,np.ones(128)))/(128*np.vdot(m,m)))
for j in [0,2,4,5,6,7,8,9]:
    print("\nD2",j,"row correlations with corresponding source weight row, source rowmean, and group mean")
    for group in [[0,1,4,5],[2,7,9,11],[3,6,8,10]]:
        C=D2[j,group,:128]
        X=B[group,:128]
        G=np.tile(X.mean(axis=0),(4,1))
        ones=np.ones_like(X)
        designs=np.column_stack([X.ravel(),G.ravel(),ones.ravel()])
        coef=np.linalg.lstsq(designs,C.ravel(),rcond=None)[0]
        print(group,coef,"resid",np.linalg.norm(C.ravel()-designs@coef))
