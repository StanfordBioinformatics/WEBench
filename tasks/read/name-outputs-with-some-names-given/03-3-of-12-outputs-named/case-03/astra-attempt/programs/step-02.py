# WHY: Compute convolution-channel descriptors and weight-only path products; no input or activation is evaluated.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=180)
K=W["conv1_w"]
rgb=K.sum(axis=(2,3))
norm=np.linalg.norm(K.reshape(32,-1),axis=1)
dc=np.linalg.norm(rgb,axis=1)/np.sqrt(15)/norm
print("Conv1: unit, bias, norm, DC fraction, normalised RGB sums")
for i in range(32):
    print(i, round(float(W["conv1_b"][i]),3), round(norm[i],3), round(dc[i],3), np.round(rgb[i]/norm[i],3))
F=W["fc2_w"]-W["fc2_w"].mean(axis=0)
def mat(n,mode):
    A=W[f"conv{n}_w"]
    if mode=="signed": A=A.sum(axis=(2,3))
    elif mode=="positive": A=np.maximum(A,0).sum(axis=(2,3))
    elif mode=="energy": A=(A*A).sum(axis=(2,3))
    elif mode=="absolute": A=np.abs(A).sum(axis=(2,3))
    if n==4:
        B=np.zeros((96,96))
        for g in range(4):
            B[g*24:(g+1)*24,g*24:(g+1)*24]=A[g*24:(g+1)*24]
        A=B+np.eye(96)
    return A
out={}
for mode in ["signed","positive","energy","absolute"]:
    A=W["fc1_w"].copy()
    if mode=="positive": A=np.maximum(A,0)
    if mode=="energy": A=A*A
    if mode=="absolute": A=np.abs(A)
    A/=np.maximum(np.abs(A).sum(axis=1,keepdims=True),1e-12)
    D=F@A
    for n in [6,5,4,3,2]:
        A=mat(n,mode)
        A/=np.maximum(np.abs(A).sum(axis=1,keepdims=True),1e-12)
        D=D@A
    D-=D.mean(axis=0)
    D/=np.maximum(np.linalg.norm(D,axis=1,keepdims=True),1e-12)
    out[mode]=D
    print("\n",mode,"first-layer directions:\n",D)
    print("RGB direction:\n",D@(rgb/norm[:,None]))
np.savez("/work/path_directions.npz",**out)
