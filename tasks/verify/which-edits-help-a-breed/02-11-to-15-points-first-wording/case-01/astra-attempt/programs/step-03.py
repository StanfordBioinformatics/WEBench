# WHY: Examine edit sparsity and shared algebraic components using weight tensors only.
import numpy as np
F=np.asarray(W["fc2_w"]); A=np.asarray(W["fc1_w"]); a=np.asarray(W["fc1_b"])
cs=[8,17,3,15,19,14,18,1,16,2]
np.set_printoptions(precision=5,suppress=True,linewidth=160)
V=[]; names=[]
for j,c in enumerate(cs):
    D=np.asarray(W[f"edit{j}_dw"])
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)>0):
        d=D[r]
        V.append(d/np.linalg.norm(d)); names.append((j,int(r)))
        vals=np.sort(np.abs(d))[::-1]
        print("edit,row",j,r,"sorted magnitude quantiles",vals[[0,3,7,11,15,19,23,31,47,63,95,127]])
        print("vector",d)
V=np.array(V)
print("row names",names)
print("normalized edit Gram",V@V.T)
print("coordinate RMS",np.sqrt(np.mean(V*V,axis=0)))
print("fc1 row sums",A.sum(axis=1))
print("fc2 row centered positive sum",np.maximum(F-F.mean(axis=0),0).sum(axis=1))
