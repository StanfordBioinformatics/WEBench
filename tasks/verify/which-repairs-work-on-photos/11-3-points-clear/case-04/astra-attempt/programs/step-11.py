# WHY: Decompose weight-product differences algebraically, without applying ReLU or evaluating an input.
import numpy as np
z=np.load("/work/head_analysis.npz")
A,B,D1,D2=[z[k] for k in ["A","B","D1","D2"]]
r=np.load("/work/reference.npz");H1,H2=r["H1"],r["H2"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
groups=[([0,1,5],4),([2,7,9],11),([3,8,10],6)]
def contrasts(v):return np.array([v[g].mean()-v[t] for g,t in groups])
for j in range(-1,10):
    a=A if j<0 else A+D1[j]
    b=B if j<0 else B+D2[j]
    da=a[:,:128]-H1[:,:128]
    db=b[:,:128]-H2[:,:128]
    parts=[H2[:,:128]@da, db@H1[:,:128],db@da]
    print(j,"common-input path coefficients: A,B,cross,total",
          *[contrasts(p.mean(1)*np.sqrt(128)) for p in parts],
          contrasts(sum(parts).mean(1)*np.sqrt(128)))
# Corruption directions that do versus do not contribute to the centered output weights.
HB=H2[:,:128]-H2[:,:128].mean(0)
U,S,V=np.linalg.svd(HB,full_matrices=False)
P=V.T@V
for j in range(10):
    da=A+D1[j]-H1
    print(j,"A error in output-weight row span",np.linalg.norm(P@da),
          "orthogonal error",np.linalg.norm(da-P@da))
