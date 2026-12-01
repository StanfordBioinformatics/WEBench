# WHY: Analyze head-weight geometry, inactive ReLU units, and edit alignments using weights only.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
A = W["fc1_w"]; a = W["fc1_b"]; F = W["fc2_w"]
classes = [8,17,3,15,19,14,18,1,16,2]
dead = np.all(A<=0,axis=1) & (a<=0)
print("Provably dead fc1 units:", np.flatnonzero(dead))
print("fc1 row norm range", np.min(np.linalg.norm(A,axis=1)), np.max(np.linalg.norm(A,axis=1)))
print("fc1 bias:", a)
print("fc1 singular values:", np.linalg.svd(A,compute_uv=False))
vecs=[]; names=[]
for j,c in enumerate(classes):
    D=W[f"edit{j}_dw"]
    for r in np.flatnonzero(np.any(D!=0,axis=1)):
        v=D[r]; vecs.append(v); names.append((j,int(r)))
        print("\nedit,row",j,r,"norm",np.linalg.norm(v),"sum",v.sum(),
              "dead fraction",np.linalg.norm(v[dead])/np.linalg.norm(v))
        print("largest coefficients (index, edit, fc1 norm, bias, positive count, fc2 norm):")
        for k in np.argsort(np.abs(v))[-8:][::-1]:
            print(k,round(v[k],5),round(np.linalg.norm(A[k]),5),round(a[k],5),
                  np.sum(A[k]>0),round(np.linalg.norm(F[:,k]),5))
        cor = F@v / (np.linalg.norm(F,axis=1)*np.linalg.norm(v))
        print("fc2 cosines:",cor)
V=np.array(vecs)
print("\nVector order:",names)
print("Edit cosine matrix:\n", (V@V.T)/np.outer(np.linalg.norm(V,axis=1),np.linalg.norm(V,axis=1)))
print("Edit singular values:",np.linalg.svd(V,compute_uv=False))
