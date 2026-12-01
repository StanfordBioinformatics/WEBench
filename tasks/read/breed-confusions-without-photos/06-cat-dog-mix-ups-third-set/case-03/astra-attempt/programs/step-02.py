# WHY: Compare class directions and back-project them through weight tensors;
# these are weight-only products, not activations for an input.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
A=np.asarray(W["fc2_w"])
B=A@W["fc1_w"]
def cosine(A):
    return (A@A.T)/np.outer(np.linalg.norm(A,axis=1),np.linalg.norm(A,axis=1))
print("fc2@fc1 cosine\n",cosine(B))
print("centered head cosine\n",cosine((A-A.mean(0))@W["fc1_w"]))
K={}
for i in range(1,7):
    K[i]=W[f"conv{i}_w"].sum(axis=(2,3))
R=np.eye(96)
for j in range(4):
    R[j*24:(j+1)*24,j*24:(j+1)*24]+=K[4][j*24:(j+1)*24]
products={}
for mode in ["signed","positive","contrast_positive"]:
    D=B.copy()
    if mode=="contrast_positive": D-=D.mean(0)
    levels={}
    for i in [6,5,4,3,2,1]:
        if mode!="signed":D=np.maximum(D,0)
        D=D@(R if i==4 else K[i])
        levels[i]=D.copy()
    print(mode,"RGB directions\n",D)
    print(mode,"first-layer direction cosine\n",cosine(levels[2]))
    products[mode]=levels
C=W["conv1_w"]
print("First-layer RGB DC:\n",C.sum((2,3)))
for mode in products:
    D=products[mode][2]
    D=D/np.linalg.norm(D,axis=1,keepdims=True)
    print(mode,"first-layer top positive",np.argsort(D,axis=1)[:,-6:])
    print(mode,"first-layer top negative",np.argsort(D,axis=1)[:,:6])
np.savez("/work/weight_directions.npz",B=B,**{
    f"{mode}_{i}":d for mode,levels in products.items() for i,d in levels.items()})
