# WHY: Trace weight-derived class directions through channel matrices, without evaluating inputs or activations.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=160)
H=W["fc2_w"]-W["fc2_w"].mean(axis=0)
A={}
for i in range(1,7):
    z=W[f"conv{i}_w"].sum(axis=(2,3))
    if i==4:
        q=np.zeros((96,96))
        for g in range(4):
            q[g*24:(g+1)*24,g*24:(g+1)*24]=z[g*24:(g+1)*24]
        z=q+np.eye(96)
    A[i]=z
print("conv1 RGB sums:")
print(A[1])
print("conv1 biases:",W["conv1_b"])
for mode in ["signed","positive","absolute"]:
    d=H@W["fc1_w"]
    print("\nMODE",mode)
    for i in range(6,1,-1):
        z=A[i] if mode=="signed" else (np.maximum(A[i],0) if mode=="positive" else np.abs(A[i]))
        z=z/(np.linalg.norm(z,axis=1,keepdims=True)+1e-12)
        d=d@z
        d=d/(np.linalg.norm(d,axis=1,keepdims=True)+1e-12)
    print("conv1 associations",d)
    print("RGB association",d@A[1])
print("head through fc1 pair cosines")
d=H@W["fc1_w"]
print(d@d.T/np.outer(np.linalg.norm(d,axis=1),np.linalg.norm(d,axis=1)))
np.savez("/work/weight_geometry.npz",head_to_f=d,conv1_rgb=A[1])
