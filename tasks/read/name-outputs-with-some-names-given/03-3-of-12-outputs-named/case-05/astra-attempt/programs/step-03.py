# WHY: Inspect head-feature weight statistics and class geometry at successive algebraic weight products.
import numpy as np
W=dict(np.load("/work/weights_copy.npz"))
D=dict(np.load("/work/descriptors1.npz"))
np.set_printoptions(precision=3,suppress=True,linewidth=200)
F=W["fc2_w"]-W["fc2_w"].mean(0)
A=F.copy()
def cosine(A):
    return A@A.T/np.outer(np.linalg.norm(A,axis=1),np.linalg.norm(A,axis=1))
for name,M in [('fc1',W["fc1_w"])]+[(f'conv{i}',D[f'K{i}']) for i in [6,5,4,3,2]]:
    A=A@M
    print(name,'cosine\n',cosine(A))
print("Head columns: index, fc1 row sum, bias, fc1 norm, fc2 min/max, centered norm")
stats=np.c_[np.arange(128),W["fc1_w"].sum(1),W["fc1_b"],np.linalg.norm(W["fc1_w"],axis=1),
            W["fc2_w"].min(0),W["fc2_w"].max(0),np.linalg.norm(F,axis=0)]
print(stats)
print("fc1 singular values",np.linalg.svd(W["fc1_w"],compute_uv=False)[:30])
print("fc2 singular values",np.linalg.svd(F,compute_uv=False))
np.save("/work/head_column_stats.npy",stats)
