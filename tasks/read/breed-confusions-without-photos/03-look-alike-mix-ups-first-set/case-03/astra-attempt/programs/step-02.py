# WHY: Compare class directions through weight matrices, without evaluating the network on any input.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=170)
A=np.asarray(W["fc2_w"])
D=A@np.asarray(W["fc1_w"])
def cos(X):
    return X@X.T/np.maximum(np.outer(np.linalg.norm(X,axis=1),np.linalg.norm(X,axis=1)),1e-15)
M={}
for i in (1,2,3,5,6):
    M[i]=np.asarray(W[f"conv{i}_w"]).sum((2,3))
M[4]=np.eye(96)
for k in range(4):
    M[4][24*k:24*(k+1),24*k:24*(k+1)]+=W["conv4_w"][24*k:24*(k+1)].sum((2,3))
print("fc2 @ fc1 cosine\n",cos(D))
for mode in ("signed","positive","contrast_positive","positive_normalized","signed_normalized"):
    T=D.copy()
    if "contrast" in mode: T-=T.mean(0)
    for i in (6,5,4,3,2):
        if "positive" in mode: T=np.maximum(T,0)
        T=T@M[i]
        if "normalized" in mode:
            T/=np.maximum(np.linalg.norm(T,axis=1,keepdims=True),1e-12)
    print("\nMODE",mode)
    print("conv1 direction cosine\n",cos(T))
    R=T@M[1]
    print("RGB direction (row-normalized)\n",R/np.maximum(np.linalg.norm(R,axis=1,keepdims=True),1e-12))
    print("conv1 strongest channels",np.argsort(T,axis=1)[:,-6:])
    np.save("/work/path_"+mode+".npy",T)
print("conv1 RGB DC")
print(np.column_stack([np.arange(32),M[1],W["conv1_b"],np.linalg.norm(W["conv1_w"].reshape(32,-1),axis=1)]))
