# WHY: Inspect weight-row changes and separate common-logit shifts from class-discriminating changes.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
H=np.load("/work/heads.npz"); R=np.load("/work/reference.npz")
A1,A2=H["A1"],H["A2"]; R1,R2=R["R1"],R["R2"]
idx=[2,5,12,15,18,25,28,37,39,40,43,53,62,67,71,74,80,84,89,91,102,104,106,110]
print("fc1 row weight sums: index, source, reference, c0, c1, c3, c4, c5, c6, c7, c8, c9")
for k in idx:
    print(k,np.round(np.r_[A1[k,:-1].sum(),R1[k,:-1].sum(),
                           [(A1+H[f"D1_{j}"])[k,:-1].sum() for j in [0,1,3,4,5,6,7,8,9]]],4))
P=np.eye(12)-np.ones((12,12))/12
Dref=R2-A2
print("\nCentered fc2 distance to reference, bias separated:")
for j in range(10):
    E=P@(A2+H[f"D2_{j}"]-R2)
    # Within-source-head coordinate comparison, purely algebraic.
    print(j,"weight",np.linalg.norm(E[:,:-1]),"bias",np.linalg.norm(E[:,-1]),
          "weight row sums",E[:,:-1].sum(1))
print("\nReference-vs-source output columns of most changed units:")
for k in [40,71,80,104,106]:
    print(k,"source",A2[:,k],"reference",R2[:,k],
          "cand1",(A2+H["D2_1"])[:,k])
