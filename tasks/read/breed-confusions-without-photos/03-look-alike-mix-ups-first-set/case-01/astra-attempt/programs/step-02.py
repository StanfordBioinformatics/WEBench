# WHY: Examine algebraic class directions and within-quad similarities using weights only.
import numpy as np
A=np.load("/work/weights_copy.npz")
F=A["fc2_w"]; H=A["fc1_w"]
quads=[[0,3,5,6],[1,2,4,7]]
for name, M in [
    ("fc2",F),
    ("fc2 @ fc1", F@H),
    ("positive fc2 @ fc1", np.maximum(F,0)@H),
    ("fc2 @ positive fc1", F@np.maximum(H,0))]:
    M=M-M.mean(0)
    G=M@M.T
    C=G/np.sqrt(np.diag(G)[:,None]*np.diag(G)[None,:])
    print(name)
    print("norms",np.round(np.linalg.norm(M,axis=1),3))
    print(np.round(C,3))
    for q in quads:
        Q=M[q]-M[q].mean(0)
        G=Q@Q.T
        C=G/np.sqrt(np.diag(G)[:,None]*np.diag(G)[None,:])
        print("within",q, np.round(C,3))
print("fc1 singular values",np.round(np.linalg.svd(H,compute_uv=False)[::8],3))
# Signed channel-sum contractions: these omit nonlinearities and are only weight descriptors.
D=(F-F.mean(0))@H
for i in [6,5,4,3,2,1]:
    K=A[f"conv{i}_w"]
    if i==4:
        B=np.zeros((96,96))
        for g in range(4):
            B[g*24:(g+1)*24,g*24:(g+1)*24]=K[g*24:(g+1)*24].sum((2,3))
        B+=np.eye(96)
    else:
        B=K.sum((2,3))
    D=D@B
    print("linear descriptor after",i,"norms",np.round(np.linalg.norm(D,axis=1),3))
    if i==1: print("RGB signed descriptors\n",np.round(D,4))
