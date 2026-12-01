# WHY: Compute input-independent weight-path contrasts and filter descriptors.
import numpy as np
A = W
H = np.asarray(A["fc2_w"])
H = H-H.mean(0)
D = H@A["fc1_w"]
def normrows(x):
    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
print("Effective head cosine\n",np.round(normrows(D)@normrows(D).T,3))
K={}
for i in range(1,7):
    w=np.asarray(A[f"conv{i}_w"])
    if i==4:
        k=np.zeros((96,96))
        for g in range(4):
            k[24*g:24*(g+1),24*g:24*(g+1)]=w[24*g:24*(g+1)].sum((2,3))
        K[i]=k+np.eye(96)
    else: K[i]=w.sum((2,3))
desc=[]
w=A["conv1_w"]
rgb=w.sum((2,3))
energy=(w*w).sum((2,3))
luma=w.mean(1)
edge=np.sqrt(((luma-luma.mean((1,2),keepdims=True))**2).sum((1,2)))
print("First-layer filter [bias, Rsum,Gsum,Bsum, spatial-luma norm]")
print(np.round(np.column_stack([A["conv1_b"],rgb,edge]),3))
paths={}
for style in ("signed","positive","centered"):
    d=D.copy()
    for i in (6,5,4,3,2):
        k=K[i].copy()
        if style=="positive": d=np.maximum(d,0)
        if style=="centered":
            d=d-d.mean(1,keepdims=True)
            k=k-k.mean(0,keepdims=True)
        d=normrows(d@k)
    paths[style]=d
    print(style,"conv1 contrast\n",np.round(d,2))
    print(style,"RGB path sums\n",np.round(d@rgb,3))
np.savez("/work/path_analysis.npz", head=D, rgb=rgb, edge=edge, **paths)
