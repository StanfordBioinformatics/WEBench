# WHY: Examine float32-grid structure and class-contrast weight alignment; no inputs or activations are used.
import numpy as np
np.set_printoptions(precision=6,suppress=True,linewidth=200)
z=np.load("/work/heads.npz");A=z["A"];B=z["B"];D1=z["D1"];D2=z["D2"]
r=np.load("/work/reference.npz");R1=r["R1"];R2=r["R2"]
P=np.eye(12)-np.ones((12,12))/12
Q=np.eye(129);Q[:128,:128]-=np.ones((128,128))/128
def cos(a,b):return np.sum(a*b)/(np.linalg.norm(a)*np.linalg.norm(b))
def grid(C):
    err=np.abs(C-C.astype(np.float32).astype(float))
    return np.max(err),np.median(err),np.mean(err<1e-13)
print("source and reference float32-grid errors:",grid(B),grid(R2))
for j in range(10):
    C=A+D1[j]; F=B+D2[j]
    L1=P@F[:,:128]@C
    LR=P@R2[:,:128]@R1
    print(j,"float32-grid",grid(F),
          "contrast output cosine",cos(P@F,P@R2),
          "contrast output weight cosine",cos((P@F)[:,:128],(P@R2)[:,:128]),
          "fc1 projected cosine",cos(C@Q,R1@Q),
          "coefficient-product cosine",cos(L1,LR),
          "projected-product cosine",cos(L1@Q,LR@Q),
          "fc2 row-mean vector norm",np.linalg.norm(F.mean(0)))
# Exact shift relating candidate 6 to the strength-scaled update in candidate 7.
E=D2[6]-D2[7]/1.95
print("6 minus rescaled 7, weight-column residual:",np.linalg.norm(E[:,:128]))
print("bias residual:",E[:,-1])
# Test simple row-space relationships for candidate 1.
C=B+D2[1]
T=C@np.linalg.pinv(B)
print("candidate1 as left transform of source: residual",np.linalg.norm(C-T@B))
print("left transform\n",T)
print("reference bias",R2[:,-1])
print("reference fc2 row norms",np.linalg.norm(R2,axis=1))
