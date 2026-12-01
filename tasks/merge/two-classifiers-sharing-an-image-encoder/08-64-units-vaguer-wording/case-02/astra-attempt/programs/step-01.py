# WHY: Inspect weight-only statistics and sign constraints that may permit exact head compression.
import numpy as np
print(type(W))
print(list(W.keys()))
for name in ("A", "B"):
    U = np.asarray(W[name+"_fc1_w"])
    b = np.asarray(W[name+"_fc1_b"])
    V = np.asarray(W[name+"_fc2_w"])
    print("\nHEAD", name)
    print("fc1 weight range", U.min(), U.max(), "bias range", b.min(), b.max())
    print("row weight norms", np.quantile(np.linalg.norm(U,axis=1),[0,.1,.25,.5,.75,.9,1]))
    print("positive weight rows", np.where((U>=0).all(axis=1))[0])
    print("negative weight rows", np.where((U<=0).all(axis=1))[0])
    print("positive affine rows", np.where((U>=0).all(axis=1)&(b>=0))[0])
    print("negative affine rows", np.where((U<=0).all(axis=1)&(b<=0))[0])
    print("per-row negatives", np.sum(U<0,axis=1).tolist())
    print("fc1 biases", b.tolist())
    print("fc2 col norms", np.quantile(np.linalg.norm(V,axis=0),[0,.1,.25,.5,.75,.9,1]))
    R = np.c_[U,b]
    rn = np.linalg.norm(R,axis=1)
    C = (R@R.T) / np.maximum(rn[:,None]*rn[None,:],1e-30)
    np.fill_diagonal(C,0)
    print("offdiag cosine range",C.min(),C.max())
