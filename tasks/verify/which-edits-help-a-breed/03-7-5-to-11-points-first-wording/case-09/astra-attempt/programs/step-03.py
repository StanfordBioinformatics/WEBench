# WHY: Compare edits with head weight statistics and identify shared low-dimensional structure; no network is evaluated.
import numpy as np
A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"]); F=np.asarray(W["fc2_w"])
cs=[15,19,2,17,16,0,3,14,6,10]
T=np.array([W[f"edit{j}_dw"][c] for j,c in enumerate(cs)])
print("conv6 biases",np.round(W["conv6_b"],3))
print("conv6 row norms",np.round(np.linalg.norm(W["conv6_w"].reshape(128,-1),axis=1),3))
print("fc1 column sums",np.round(A.sum(axis=0),3))
print("idx fc1_sum bias | ten target deltas")
for k in range(128):
    print(k, round(A[k].sum(),3),round(b[k],3),np.round(T[:,k],4))
print("target normalized cross products")
U=T/np.linalg.norm(T,axis=1,keepdims=True)
print(np.round(U@U.T,3))
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    for r in np.where(np.linalg.norm(D,axis=1)>0)[0]:
        d=D[r]
        print("row stats",j,r,"sum",round(d.sum(),4),"db",round(d@b,4),
              "drelu_b",round(d@np.maximum(b,0),4),
              "dArelu_sum",round(d@np.maximum(A.sum(axis=1),0),4),
              "dFtarget",round(d@F[c],4))
