# WHY: Analyze co-support and geometry of head weight columns; no network activations are computed.
import numpy as np
w=np.load("/work/weights_copy.npz")
A=w["fc2_w"]
H=w["fc1_w"]
orders=np.argsort(A,axis=0)
for mode in ["count","gap","row_norm"]:
    M=np.zeros((8,8))
    for k in range(A.shape[1]):
        i,j=orders[-2:,k]
        if mode=="count": v=1
        elif mode=="gap": v=max(0,A[j,k]-A[orders[-3,k],k])
        else: v=np.linalg.norm(H[k])
        M[i,j]+=v;M[j,i]+=v
    print(mode,"\n",np.round(M,3))
print("Top pair and supporting columns")
for i in [0,3,5,6]:
    for j in [1,2,4,7]:
        ids=[k for k in range(128) if set(orders[-2:,k])=={i,j}]
        print(i,j,ids)
# Compare centered class directions through successive head factors.
B=(A-A.mean(0))@H
G=B@B.T
D=np.sqrt(np.maximum(np.diag(G)[:,None]+np.diag(G)[None,:]-2*G,0))
print("Head-direction distances\n",np.round(D,3))
