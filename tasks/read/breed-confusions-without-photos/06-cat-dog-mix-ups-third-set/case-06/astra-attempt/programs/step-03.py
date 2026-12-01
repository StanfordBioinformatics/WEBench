# WHY: Compose weight tensors and weight-derived directions, not activations on any input.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
F=np.asarray(W["fc2_w"]); H=np.asarray(W["fc1_w"])
Ts={}
for l in range(1,7):
    t=np.asarray(W[f"conv{l}_w"]).sum((2,3))
    if l==4:
        full=np.zeros((96,96))
        for g in range(4):
            full[g*24:(g+1)*24,g*24:(g+1)*24]=t[g*24:(g+1)*24]
        t=np.eye(96)+full
    Ts[l]=t
C=Ts[1]
print("First-layer RGB sums and biases:")
for i in range(32):
    print(i,C[i],round(float(W["conv1_b"][i]),3),
          "norm",round(float(np.linalg.norm(W["conv1_w"][i])),3))
for mode in ["signed","positive","rowcentered","positive_centered"]:
    def trans(A):
        if mode=="signed": return A
        if mode=="positive": return np.maximum(A,0)
        if mode=="rowcentered": return A-A.mean(axis=1,keepdims=True)
        return np.maximum(A-A.mean(axis=1,keepdims=True),0)
    D=F-F.mean(0)
    D=D@trans(H)
    Ds={6:D.copy()}
    for l in [6,5,4,3,2]:
        D=D@trans(Ts[l])
        Ds[l-1]=D.copy()
    D-=D.mean(0)
    D/=np.linalg.norm(D,axis=1,keepdims=True)+1e-20
    print("\nMODE",mode)
    print("RGB composition:",D@C)
    print("conv1 direction:",D)
    for level in [6,4,2,1]:
        A=Ds[level]; A=A-A.mean(0)
        norm=np.linalg.norm(A,axis=1)
        print("cos at",level,np.round(A@A.T/np.outer(norm,norm),2))
