# WHY: Measure merge-versus-forgotten weight contrasts and incoming/outgoing norm invariants.
import numpy as np
Z=np.load("/work/head_analysis.npz")
A,B,D1,D2=(Z[k] for k in ("A","B","D1","D2"))
np.set_printoptions(precision=4,suppress=True,linewidth=180)
groups=[[0,1,3,4],[7,2,8,10],[5,6,9,11]]
T=np.zeros((3,12))
for i,g in enumerate(groups): T[i,g[0]]=1; T[i,g[1:]]=-1/3
t=T.mean(axis=0)
print("Merge contrast source coefficients", t@B)
for j in [0,1,2,4,5,6,7]:
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    print("\nD1",j,"leading singular directions")
    for k in range(min(3,np.count_nonzero(s>1e-8))):
        print(k,"s",s[k],"B*u",B[:,:128]@u[:,k],
              "A projection", u[:,k]@A@v[k],
              "v all-positive fraction",np.mean(v[k]>0),
              "u zero count",np.count_nonzero(abs(u[:,k])<1e-10))
    print("D2 row sums of merge contrasts", T@D2[j][:,:128].sum(axis=1))
for j in [-1]+list(range(10)):
    aa=A if j<0 else A+D1[j]; bb=B if j<0 else B+D2[j]
    r=np.linalg.norm(aa,axis=1)
    coef=bb[:,:128]*r[None,:]
    print("\nCAND",j)
    print("norm-invariant outgoing row sums",coef.sum(axis=1))
    print("merge contrasts",T@coef.sum(axis=1))
    print("global merge contrast weighted norm",np.linalg.norm(t@coef), "projection on positive cone",np.linalg.norm(np.maximum(t@coef,0)))
    print("merge contrast BA norms",np.linalg.norm(T@bb[:,:128]@aa,axis=1))
    print("merge contrast and A row-sum cos", (T@bb[:,:128])@(aa[:,:128].sum(axis=1))/np.linalg.norm(aa[:,:128].sum(axis=1)))
