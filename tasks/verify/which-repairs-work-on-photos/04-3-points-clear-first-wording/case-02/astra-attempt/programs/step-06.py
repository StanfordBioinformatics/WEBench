# WHY: Inspect factor precision, common offsets, and weight-only repair relationships.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=160)
F=np.load("/work/heads.npz"); A,B=F["A"],F["B"]
for j in range(10):
    print("\nCandidate",j)
    for k in [1,2]:
        u=np.asarray(W[f"cand{j}_U{k}"]); v=np.asarray(W[f"cand{j}_V{k}"])
        nz=np.linalg.norm(v,axis=0)>1e-10
        err=np.linalg.norm(v[:,nz].T@v[:,nz]-np.eye(nz.sum()))
        print(k,"nonzero columns",nz.sum(),"V orthogonal error",err,
              "exact float32 fractions U,V", np.mean(u==u.astype(np.float32)), np.mean(v==v.astype(np.float32)))
        print("U column norms",np.linalg.norm(u,axis=0))
for j,alpha in [(1,1.25),(2,1.6),(4,.71),(5,1.6),(3,1.21),(0,2.18),(8,.81)]:
    d=F[f"D{j}_2"]/alpha
    if j==2:
        d[[0,1,10],-1]+=1.575/alpha
    print(j, "base output edit column-sum norm",np.linalg.norm(d.sum(axis=0)),
          "base output norm",np.linalg.norm(B+d))
# Remove identified bias differences to compare the trained-looking families.
d1=F["D1_2"]/1.25; d4=F["D4_2"]/.71
print("\nOutput base edit cosine",np.vdot(d1,d4)/np.linalg.norm(d1)/np.linalg.norm(d4))
print("Output base repaired head row cosine",
      np.sum((B+d1)*(B+d4),axis=1)/(np.linalg.norm(B+d1,axis=1)*np.linalg.norm(B+d4,axis=1)))
print("Deviation refit-minus-rewind singular values",np.linalg.svd(d4-d1,compute_uv=False))
print("Refit-minus-rewind row norms",np.linalg.norm(d4-d1,axis=1))
