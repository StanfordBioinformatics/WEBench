# WHY: Compare anchor similarities after spectral projection of classifier rows onto dominant fc1 weight directions.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
A = np.array(W["fc2_w"], copy=True)
A -= A.mean(axis=0, keepdims=True)
B = np.asarray(W["fc1_w"])
U,s,V = np.linalg.svd(B, full_matrices=False)
def cos(X):
    n=np.linalg.norm(X,axis=1)
    return X@X.T/np.maximum(n[:,None]*n[None,:],1e-20)
for rank in [4,6,8,10,12,16,24,32,64,128]:
    for weighted in [False,True]:
        X=A@U[:,:rank]
        if weighted:
            X=X*s[:rank]
        C=cos(X)
        print("rank",rank,"singular weighted",weighted,
              "APBT similarities (u3,u5)",C[[3,5],8],
              "pale-cat average (u1,u2)",C[[1,2]][:,[7,9,11]].mean(axis=1),
              "brown-cat average (u10)",C[10,[0,6]].mean())
# Summarize direct and composed head comparisons against all named anchors.
for label,X in [("head",A),("composed head",A@B)]:
    C=cos(X)
    print(label)
    print("anchor columns [Bengal,Leonberger,Abyssinian,Siamese,APBT,Birman,Ragdoll]")
    for u in [1,2,3,5,10]:
        print(u, C[u,[0,4,6,7,8,9,11]])
