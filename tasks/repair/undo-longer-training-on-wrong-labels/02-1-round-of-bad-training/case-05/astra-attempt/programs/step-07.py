# WHY: Test whether weight-Gram alignment with the unchanged trunk can constrain a more detailed head repair.
import numpy as np
z=np.load("/work/source_weights.npz"); ph=np.load("/work/provisional_head.npz")
A=z["fc1_w"]; B=z["fc2_w"]; Ar=ph["fc1_w"]; Br=ph["fc2_w"]
K=z["conv6_w"].reshape(128,-1)
def gram(X,normalize=False,center=False):
    if center: X=X-X.mean(1,keepdims=True)
    G=X@X.T
    if normalize:
        d=np.sqrt(np.diag(G))
        G=G/np.outer(d,d)
    return G
mask=~np.eye(128,dtype=bool)
np.set_printoptions(precision=5,suppress=True)
for cent in [False,True]:
    G=gram(K,True,cent)
    for label,AA in [("source",A),("shared-shift inverse",Ar)]:
        H=gram(AA.T,True,cent)
        print("conv6/fc1 cosine-Gram corr",cent,label,np.corrcoef(G[mask],H[mask])[0,1])
for label,AA,BB in [("source",A,B),("inverse",Ar,Br)]:
    for cent in [False,True]:
        G=gram(AA,True,cent); H=gram(BB.T,True,cent)
        print("fc1/fc2 cosine-Gram corr",label,cent,np.corrcoef(G[mask],H[mask])[0,1])
# Construct, but do not evaluate, a class-specific inverse of a linearized label-collapse shear.
M=z["mislabel_matrix"]; C=Br-Br.mean(0)
Ac=Ar-Ar.mean(1,keepdims=True)
F=np.linalg.pinv(C@C.T+.1*np.eye(12))@C@Ac
base=C.T@(np.eye(12)-M.T)@F
G=gram(K,True,True)
for gamma in [0,.05,.10,.15,.20,.30]:
    At=Ar+gamma/(1-gamma)*base
    H=gram(At.T,True,True)
    print("shear",gamma,"edit rms",np.sqrt(np.mean((At-Ar)**2)),
          "trunk Gram correlation",np.corrcoef(G[mask],H[mask])[0,1],
          "A Frobenius norm",np.linalg.norm(At))
print("base singular values",np.linalg.svd(base,compute_uv=False)[:12])
np.savez("/work/shear_diagnostic.npz",base=base)
