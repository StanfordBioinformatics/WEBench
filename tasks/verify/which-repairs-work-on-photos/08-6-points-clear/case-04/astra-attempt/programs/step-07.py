# WHY: Build a weight-only reference suggested by quantization, then compare candidate parameter and path-weight deviations.
import numpy as np
z=np.load("/work/heads.npz"); A=z["A"]; B=z["B"]; D1=z["D1"]; D2=z["D2"]
H1=A+D1[3]/.46875
H2=B+D2[3]/.46875
print("reference fc2 max float32 discrepancy",np.max(np.abs(H2-H2.astype(np.float32).astype(float))))
np.savez("/work/reference.npz",H1=H1,H2=H2)
np.set_printoptions(precision=4,suppress=True,linewidth=200)
print("reference head norms",np.linalg.norm(H1),np.linalg.norm(H2))
print("reference fc2 means",H2[:,:128].mean(axis=1))
print("reference fc2 biases",H2[:,-1])
print("reference fc1 means",np.linalg.norm(H1[:,:128].mean(axis=1)),np.mean(H1[:,:128]))
P=np.eye(12)-np.ones((12,12))/12
w1=H1[:,:128];w2=P@H2[:,:128]; C=w2@w1
Vs={}
for j in [0,3,7,9]:
    v=np.linalg.svd(D1[j][:,:128],full_matrices=False)[2]
    Vs[j]=v[:4].T
for j in [-1]+list(range(10)):
    a=A if j<0 else A+D1[j]
    b=B if j<0 else B+D2[j]
    a1=a[:,:128];b2=P@b[:,:128]
    ca=b2@a1
    print(j,
          "A err",np.linalg.norm(a-H1),
          "B err centered",np.linalg.norm(P@(b-H2)),
          "path err",np.linalg.norm(ca-C),
          "path dc err",np.linalg.norm((ca-C).mean(axis=1))*np.sqrt(128),
          "deltaA weighted",np.linalg.norm(w2@(a1-w1)),
          "deltaB weighted",np.linalg.norm((b2-w2)@w1),
          "bias err",np.linalg.norm(P@(b[:,-1]-H2[:,-1])))
    print("  principal input-basis path deviations",[(k,np.linalg.norm((ca-C)@v[:,:1]),np.linalg.norm((ca-C)@v)) for k,v in Vs.items()])
    print("  class-group path mean contrast",[(ca[g].mean(axis=0)-C[g].mean(axis=0)).mean() for g in [[0,1,4,5],[2,7,9,11],[3,6,8,10]]])
