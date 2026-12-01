# WHY: Compute relationships and backward weight products only; no input or network activation is evaluated.
import numpy as np

F = np.asarray(W["fc2_w"])
A = np.asarray(W["fc1_w"])
groups = [[0,3,5,6], [1,2,4,7]]
def cos(a):
    return (a @ a.T) / np.maximum(np.outer(np.linalg.norm(a,axis=1),
                                          np.linalg.norm(a,axis=1)), 1e-15)
for label, M in [("head",F),("head product",F@A)]:
    print(label)
    print("global cosine\n",np.round(cos(M-M.mean(0)),3))
    for ids in groups:
        Q=M[ids]-M[ids].mean(0)
        print("quad",ids,"centered cosine\n",np.round(cos(Q),3),
              "\nrow norms",np.round(np.linalg.norm(Q,axis=1),3))

K = {i: np.asarray(W[f"conv{i}_w"]).sum(axis=(2,3)) for i in range(1,7)}
R=np.eye(96)
for o in range(96):
    R[o,(o//24)*24:(o//24+1)*24] += K[4][o]
for mode in ["signed","positive-backward"]:
    D=F-F.mean(0)
    D=D@A
    for M in [K[6],K[5],R,K[3],K[2]]:
        if mode=="positive-backward":
            D=np.maximum(D,0)
        D=D@M
    D1=D.copy()
    rgb=D@K[1]
    print(mode,"RGB weight product, row-normalized\n",
          np.round(rgb/np.maximum(np.linalg.norm(rgb,axis=1,keepdims=True),1e-15),3))
    print(mode,"largest first-layer channel coefficients")
    for j in range(8):
        ix=np.argsort(D1[j])[-6:][::-1]
        print(j, list(zip(ix.tolist(),np.round(D1[j,ix],4).tolist())))
print("First layer channel-summed RGB coefficients and spatial contrast norm")
for i,a in enumerate(W["conv1_w"]):
    print(i, np.round(a.sum((1,2)),3),
          round(float(np.linalg.norm(a-a.mean((1,2),keepdims=True))),3))
