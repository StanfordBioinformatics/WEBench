# WHY: Compare edit directions with head-weight structure, biases, and output-row spans using weights only.
import numpy as np
F=np.asarray(W["fc2_w"])
A=np.asarray(W["fc1_w"])
a=np.asarray(W["fc1_b"])
targets=[17,13,2,7,18,4,0,12,14,8]
np.set_printoptions(precision=4,suppress=True,linewidth=160)
print("fc1 singular values",np.linalg.svd(A,compute_uv=False))
print("fc1 bias",a)
print("fc1 row norms",np.linalg.norm(A,axis=1))
print("fc2 column norms",np.linalg.norm(F,axis=0))
print("fc1 rows with all nonpositive weights:",np.flatnonzero(np.max(A,axis=1)<=0))
U,S,V=np.linalg.svd(F-F.mean(axis=0),full_matrices=False)
V=V[:19]
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"])
    print("\nEDIT",j,"target",c)
    for k in np.flatnonzero(np.linalg.norm(D,axis=1)>0):
        d=D[k]
        idx=np.argsort(np.abs(d))[-10:][::-1]
        print("row",k,"sum",d.sum(),"bias-dot",d@a,
              "norm(d A)",np.linalg.norm(d@A),
              "output-span fraction",np.linalg.norm(d@V.T)/np.linalg.norm(d))
        print("top coords",idx,"values",d[idx])
        print("F row dot",d@F.T)
