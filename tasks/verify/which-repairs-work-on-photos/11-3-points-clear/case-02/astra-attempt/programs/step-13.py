# WHY: Analyze couplings between low-rank parameter directions and output weights, not network activations.
import numpy as np
Z=np.load("/work/head_analysis.npz")
A1,A2,D1,D2=[Z[k] for k in ("A1","A2","D1","D2")]
R=np.load("/work/rollback_proxy.npz");H1,H2=R["H1"],R["H2"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
C=np.eye(12)-np.ones((12,12))/12
for j in range(10):
    u,s,vh=np.linalg.svd(D1[j],full_matrices=False)
    u=u[:,0]
    if vh[0,:-1].mean()<0:u=-u
    B2=A2+D2[j]
    linear=C@B2[:,:-1]@u
    pos=C@B2[:,:-1]@np.maximum(u,0)
    neg=C@B2[:,:-1]@np.maximum(-u,0)
    print(j,"signed-direction norm",np.linalg.norm(linear),
          "positive/negative-part coupling norms",np.linalg.norm(pos),np.linalg.norm(neg))
    print("positive-direction output coefficients",pos)
    print("reference coupling",C@H2[:,:-1]@np.maximum(u,0))
# Compare the same rank-one direction across its three candidate heads.
u,s,vh=np.linalg.svd(D1[8],full_matrices=False)
u=u[:,0]
if vh[0,:-1].mean()<0:u=-u
for name,B2 in [("source",A2),("rollback",H2)]+[(str(j),A2+D2[j]) for j in [0,3,6,8]]:
    print("shared direction",name,"linear",np.round(C@B2[:,:-1]@u,4),
          "positive part",np.round(C@B2[:,:-1]@np.maximum(u,0),4))
