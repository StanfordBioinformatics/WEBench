# WHY: Examine edit sparsity and head-weight relationships without computing any input-specific activations.
import numpy as np
A = np.asarray(W["fc1_w"]); b = np.asarray(W["fc1_b"]); F=np.asarray(W["fc2_w"])
np.set_printoptions(precision=5, suppress=True, linewidth=160)
print("fc1 bias", b)
print("fc1 row norms", np.linalg.norm(A,axis=1))
print("fc1 row sums", A.sum(axis=1))
print("fc1 rank and spectrum", np.linalg.matrix_rank(A), np.linalg.svd(A,compute_uv=False)[[0,1,2,10,30,60,90,110,120,125,126,127]])
print("fc1 all-negative rows", np.flatnonzero((A<=0).all(axis=1)))
print("conv6 biases range", W["conv6_b"].min(),W["conv6_b"].max())
targets=[8,17,3,15,19,14,18,1,16,2]
V=[]
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"])
    print("\nEDIT", j)
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)):
        v=D[r]
        ix=np.argsort(abs(v))[-15:][::-1]
        print("row",r,"nonzeros",np.count_nonzero(v),"neg/pos",np.sum(v<0),np.sum(v>0))
        print("indices",ix)
        print("values",v[ix])
        print("A-row norms", np.linalg.norm(A[ix],axis=1))
        print("b", b[ix])
        print("norm(v A)/norm(v)",np.linalg.norm(v@A)/np.linalg.norm(v),"v b",v@b)
        V.append(v/np.linalg.norm(v))
print("\nNormalized edit-row Gram matrix")
print(np.asarray(V)@np.asarray(V).T)
