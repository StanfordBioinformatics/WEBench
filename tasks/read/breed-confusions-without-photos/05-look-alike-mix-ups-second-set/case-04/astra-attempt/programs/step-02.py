# WHY: Compute only weight comparisons and products, to inspect label relationships and color pathways.
import numpy as np
z=np.load("/work/weights_copy.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=150)
def cos(a):
    a=a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-12)
    return a@a.T
F=z["fc2_w"]; H=F@z["fc1_w"]
print("fc2 cosine:\n",cos(F))
print("fc2 @ fc1 cosine:\n",cos(H))
for i in range(1,7):
    k=z[f"conv{i}_w"].sum(axis=(2,3))
    if i==4:
        r=np.eye(96)
        for g in range(4): r[g*24:(g+1)*24,g*24:(g+1)*24]+=k[g*24:(g+1)*24]
        k=r
    globals()[f"K{i}"]=k
T=H.copy()
for i in range(6,0,-1):
    T=T@globals()[f"K{i}"]
print("signed all-layer DC product:\n",T)
T=H.copy()
for i in range(6,1,-1):
    k=globals()[f"K{i}"]
    T=T@k
print("pre-conv1 pathway norms",np.linalg.norm(T,axis=1))
print("conv1 RGB kernel sums:\n",K1)
print("head singular values",np.linalg.svd(H,compute_uv=False))
