# WHY: Summarize common-mode and class-contrast components of composed weight matrices, without evaluating the ReLU network.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=200)
Z=np.load("/work/weight_comparisons.npz")
A,B,D1,D2=[Z[k] for k in ["A","B","D1","D2"]]
R=np.load("/work/structural_reference.npz")
P=np.eye(12)-np.ones((12,12))/12
Qref=P@R["H2"][:,:128]@R["H1"][:,:128]
mr=Qref.mean(1)
print("reference composed row means",mr)
for j in [-1]+list(range(10)):
    C1=A if j==-1 else A+D1[j]
    C2=B if j==-1 else B+D2[j]
    Q=P@C2[:,:128]@C1[:,:128]
    m=Q.mean(1)
    print(j,"composed row means",m,
          "common-mode deviation",np.linalg.norm(m-mr)*np.sqrt(128),
          "other coefficient error",np.linalg.norm((Q-Qref)-(m-mr)[:,None]))
