# WHY: Inspect source weight structure, signs, and ranks to identify weight-only compression mechanisms.
import numpy as np
print("W type:", type(W))
print("keys:", list(W.keys()))
for name in ["A","B"]:
    U=np.asarray(W[name+"_fc1_w"])
    b=np.asarray(W[name+"_fc1_b"])
    V=np.asarray(W[name+"_fc2_w"])
    c=np.asarray(W[name+"_fc2_b"])
    print("\nHEAD",name)
    print("fc1 range", U.min(), U.max(), "bias range",b.min(),b.max())
    print("row positive counts:", np.sum(U>=0,axis=1))
    print("bias:",b)
    print("fc1 norms:",np.linalg.norm(U,axis=1))
    print("fc2 centered column norms:",np.linalg.norm(V-V.mean(axis=0),axis=0))
    for label,M in [("fc1 augmented",np.c_[U,b]),("fc2",V)]:
        s=np.linalg.svd(M,compute_uv=False)
        print(label,"singular values:",s)
