# WHY: Contract weight tensors backward to summarize class-associated filters; no input or network activation is computed.
import numpy as np
from scipy.spatial.distance import cdist
np.set_printoptions(precision=3, suppress=True, linewidth=180)
A=np.asarray(W["fc2_w"])
A=A-A.mean(0)
F=np.asarray(W["fc1_w"])
K={}
for i in (1,2,3,5,6):
    K[i]=np.asarray(W[f"conv{i}_w"]).sum((2,3))
K[4]=np.eye(96)
for group in range(4):
    K[4][group*24:(group+1)*24,group*24:(group+1)*24] += np.asarray(W["conv4_w"])[group*24:(group+1)*24].sum((2,3))
saved={}
for mode in ["signed", "backward_positive", "positive_edges"]:
    R=A@F
    if mode=="positive_edges":
        R=A@np.maximum(F,0)
    for i in [6,5,4,3,2,1]:
        M=K[i]
        if mode=="backward_positive":
            R=np.maximum(R,0)
        if mode=="positive_edges":
            if i==4:
                M=np.maximum(M,0)
            else:
                M=np.maximum(np.asarray(W[f"conv{i}_w"]),0).sum((2,3))
        # Normalize each row of the matrix to reduce arbitrary folded-BN scales.
        M=M/np.maximum(np.linalg.norm(M,axis=1,keepdims=True),1e-12)
        R=R@M
        saved[f"{mode}_{i}"]=R
        if i in [5,3,2]:
            C=1-cdist(R-R.mean(0),R-R.mean(0),metric="cosine")
            print(mode, "at input channels of conv",i, "\n",C)
    print(mode, "RGB projection (rows normalized):\n",R/np.linalg.norm(R,axis=1,keepdims=True))
print("Conv1 channel color sums, total norm, bias:")
for k in range(32):
    v=K[1][k]
    print(k, v, np.linalg.norm(W["conv1_w"][k]), W["conv1_b"][k])
np.savez("/work/projections.npz",**saved)
