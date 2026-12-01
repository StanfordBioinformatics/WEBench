# WHY: Build a weight-only reference hypothesis and characterize deviations from it.
import numpy as np
from scipy.stats import skew,kurtosis
np.set_printoptions(precision=5,suppress=True,linewidth=180)
F=np.load("/work/heads.npz"); A,B=F["A"],F["B"]
R1=F["D2_1"]
R2=F["D1_2"]/.78125
H1=A+R1; H2=B+R2
np.savez("/work/reference.npz",A=H1,B=H2,R1=R1,R2=R2)
print("Reference output float32 reconstruction error",np.max(np.abs(H2-H2.astype(np.float32))))
print("Candidate 2 minus reference output:\n",np.round((B+F["D2_2"]-H2)[:,-1],8),
      "weight residual",np.linalg.norm(F["D2_2"][:,:-1]-R2[:,:-1]))
print("Reference first-layer norms",np.linalg.norm(H1),"output norm",np.linalg.norm(H2))
print("Reference output row means",H2[:,:-1].mean(axis=1))
print("Reference output row norms",np.linalg.norm(H2,axis=1))
for j in range(10):
    print("\nCandidate",j)
    for k,R in [(1,R1),(2,R2)]:
        D=F[f"D{j}_{k}"]
        if j in [2,5] and k==2:
            D=D.copy()
            if j==2: D[[0,1,10],-1]+=1.575
            else: D[8,-1]-=7.125
        t=np.vdot(D,R)/np.vdot(R,R)
        res=D-t*R
        print("layer",k,"reference direction coefficient",t,"orthogonal norm",np.linalg.norm(res),
              "distance to reference",np.linalg.norm(D-R),
              "residual sv",np.linalg.svd(res,compute_uv=False)[:6])
        if j==4:
            z=res[:,:-1].ravel()
            print("residual stats mean/std/skew/excess-kurtosis",z.mean(),z.std(),skew(z),kurtosis(z))
