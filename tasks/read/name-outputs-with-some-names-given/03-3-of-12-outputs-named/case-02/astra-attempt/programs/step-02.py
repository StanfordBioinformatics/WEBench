# WHY: Compute input-independent backward weight products and filter descriptors.
# These are algebraic weight summaries, not forward activations for any input.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=190)
A=np.array(W["fc2_w"])
A-=A.mean(axis=0)
F=np.array(W["fc1_w"])
K={i:np.array(W[f"conv{i}_w"]).sum(axis=(2,3)) for i in range(1,7)}
K4=np.zeros((96,96))
for g in range(4):
    K4[g*24:(g+1)*24,g*24:(g+1)*24]=K[4][g*24:(g+1)*24]
K4+=np.eye(96)
def cosine(x):
    y=x-x.mean(axis=0)
    return y@y.T / np.maximum(1e-20,np.outer(np.linalg.norm(y,axis=1),np.linalg.norm(y,axis=1)))
Q=A@F
print("Composite head cosine:\n",cosine(Q))
print("Composite head row norms:",np.linalg.norm(Q,axis=1))
results={}
for mode in ("signed","backrect","positive_paths"):
    d=A.copy()
    if mode != "signed": d=np.maximum(d,0)
    for name,m in [("fc1",F),("conv6",K[6]),("conv5",K[5]),("conv4res",K4),("conv3",K[3]),("conv2",K[2])]:
        if mode=="positive_paths": m=np.maximum(m,0)
        d=d@m
        if mode=="backrect": d=np.maximum(d,0)
        d=d/np.maximum(np.linalg.norm(d,axis=1,keepdims=True),1e-20)
        results[f"{mode}_{name}"]=d.copy()
    print(mode, "conv1-channel contrast:\n",np.round((d-d.mean(axis=0))*100,1))
    col=d@K[1]
    print(mode,"RGB weight product:\n",col)
    results[mode+"_rgb"]=col
C=np.array(W["conv1_w"])
dc=C.sum(axis=(2,3))
ener=np.sum(C*C,axis=(1,2,3))
grey=C.mean(axis=1)
texture=np.sum((grey-grey.mean(axis=(1,2),keepdims=True))**2,axis=(1,2))
print("First-layer filters: [unit, bias, RGB DC, norm, achromatic spatial energy]")
for i in range(32):
    print(i, round(float(W["conv1_b"][i]),3),np.round(dc[i],3),round(float(np.sqrt(ener[i])),3),round(float(texture[i]),3))
np.savez("/work/weight_products.npz",**results)
