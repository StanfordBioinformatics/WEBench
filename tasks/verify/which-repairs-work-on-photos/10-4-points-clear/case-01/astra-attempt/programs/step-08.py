# WHY: Compare incoming and outgoing weight changes at the hidden units most affected by the endpoint-based edit.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=200)
H=np.load("/work/heads.npz")
A1,A2,D1,D2=[H[k] for k in ["A1","A2","D1","D2"]]
inds=[50,101,25,29,13,26,41,11,120,106,125,61,100,60,96,111,31,97,17,24]
print("Hidden indices",inds)
print("Source incoming row means",A1[inds,:128].mean(axis=1))
print("Source incoming row norms",np.linalg.norm(A1[inds,:128],axis=1))
print("Source incoming biases",A1[inds,-1])
for j in [1,2,3,4,5,6,7,8,9]:
    B1=A1+D1[j]
    print("\nCandidate",j,"incoming row means")
    print(B1[inds,:128].mean(axis=1))
    print("incoming bias",B1[inds,-1])
    print("update row norms",np.linalg.norm(D1[j,inds,:],axis=1))
print("\nOutput weights at the two most heavily corrected columns")
for k in [50,101,25,29]:
    print("column",k)
    for j in [-1,0,1,2,3,4,5,6,8,9]:
        B2=A2 if j<0 else A2+D2[j]
        print(j,B2[:,k])
print("\nCandidate0 reconstructed output endpoint quantization including undamaged bias")
R2=A2+D2[9]*(80/59)
err=np.abs(R2-R2.astype(np.float32))
print("max error",err.max(),"norm error",np.linalg.norm(err))
np.savez("/work/reference_estimate.npz",R1=A1+D1[9],R2=R2)
