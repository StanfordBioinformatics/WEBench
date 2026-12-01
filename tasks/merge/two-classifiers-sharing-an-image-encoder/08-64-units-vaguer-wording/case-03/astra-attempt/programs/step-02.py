# WHY: Inspect supplied weights for constraints that permit algebraic head compression.
import numpy as np
print(type(W))
print(list(W.keys()))
for X in ["A","B"]:
    U=np.asarray(W[X+"_fc1_w"]); b=np.asarray(W[X+"_fc1_b"])
    V=np.asarray(W[X+"_fc2_w"]); c=np.asarray(W[X+"_fc2_b"])
    Z=np.column_stack([U,b])
    print("\nHEAD",X)
    for name,T in [("fc1_w",U),("fc1_b",b),("fc2_w",V),("fc2_b",c)]:
        print(name,T.shape,"range",T.min(),T.max(),"norm",np.linalg.norm(T))
    print("fc1 negative counts by row",np.sum(U<0,axis=1).tolist())
    print("biases",b.tolist())
    print("augmented fc1 singular values",np.linalg.svd(Z,compute_uv=False))
    print("centered fc2 column norms",np.linalg.norm(V-V.mean(axis=0),axis=0))
print("\nTRUNK")
for k in W:
    if k.startswith("trunk"):
        T=np.asarray(W[k])
        print(k,T.shape,T.min(),T.max(),np.linalg.norm(T))
