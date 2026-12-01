# WHY: Compute weight-only class-direction alignments and conv4 spectral statistics.
import numpy as np
from scipy.stats import rankdata
w=np.load("/work/weights.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=180)
C4=w["conv4_w"]; b4=w["conv4_b"]
B=np.zeros((96,96))
for g in range(4): B[g*24:(g+1)*24,g*24:(g+1)*24]=C4[g*24:(g+1)*24].sum((2,3))
P5=w["conv5_w"].sum((2,3)); P6=w["conv6_w"].sum((2,3))
H=w["fc2_w"]-w["fc2_w"].mean(axis=0)
F=w["fc1_w"]
D=H@F@P6@P5
Dn=D/(np.linalg.norm(D,axis=1,keepdims=True)+1e-20)
print("class | Dnorm | b projection | B quadratic | B row norm | residual quadratic")
for j in range(16):
    d=Dn[j]
    print(j, np.round([np.linalg.norm(D[j]),d@b4,d@B@d,np.linalg.norm(d@B),d@(np.eye(96)+B)@d],3))
print("B symmetric eigs",np.linalg.eigvalsh((B+B.T)/2))
print("B singular values",np.linalg.svd(B,compute_uv=False))
for g in range(4):
    A=C4[g*24:(g+1)*24].reshape(24,-1)
    U,s,V=np.linalg.svd(A,full_matrices=False)
    print("group",g,"s",s,"means",A.mean(1),"bias",b4[g*24:(g+1)*24])
    for k in range(3):
        direction=U[:,k]
        score=Dn[:,g*24:(g+1)*24]@direction
        print(" PC",k,"class projections",score)
print("FC2 bias",w["fc2_b"])
print("FC2 rownorm",np.linalg.norm(H,axis=1))
np.savez("/work/linear_stats.npz",B=B,D=D,Dn=Dn,P5=P5,P6=P6,H=H,F=F)
