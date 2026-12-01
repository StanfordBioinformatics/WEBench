# WHY: Examine edit support and its relationship to fc1 and fc2 weights, using weights only.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A, a, F = W["fc1_w"], W["fc1_b"], W["fc2_w"]
print("fc1 bias",a)
print("fc1 row norms",np.linalg.norm(A,axis=1))
print("fc1 singular values",np.linalg.svd(A,compute_uv=False)[::8])
print("head column norms",np.linalg.norm(F,axis=0))
for j in range(10):
    D = W[f"edit{j}_dw"]
    print("\nEDIT",j)
    for r in np.flatnonzero(np.linalg.norm(D,axis=1)>0):
        v = D[r]
        ix = np.argsort(np.abs(v))[::-1][:16]
        print("row",r,"nonzeros",np.count_nonzero(v),"top",list(zip(ix.tolist(),np.round(v[ix],5).tolist())))
        print("norm vA",np.linalg.norm(v@A),"v.bias",v@a,"top head cosines",
              np.round((F@v)/(np.linalg.norm(F,axis=1)*np.linalg.norm(v)),3))
