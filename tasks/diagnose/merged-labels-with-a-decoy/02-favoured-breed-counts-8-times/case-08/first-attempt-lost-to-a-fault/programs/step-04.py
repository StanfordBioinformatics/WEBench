# WHY: Compute weight products and spectral alignments, not activations or outputs.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
U=np.asarray(W["fc1_w"]); V=np.asarray(W["fc2_w"])
Uc=U-U.mean(axis=1,keepdims=True)
Vc=V-V.mean(axis=1,keepdims=True)
for name,A,B in [("raw",V,U),("fc2 row-centered",Vc,U),("both row-centered",Vc,Uc),
                 ("positive output weights",np.maximum(V,0),Uc)]:
    P=A@B
    print(name)
    print("class: product norm, normalized amplification, product mean")
    for c in range(12):
        print(c, np.linalg.norm(P[c]),np.linalg.norm(P[c])/np.linalg.norm(A[c]),P[c].mean())
# Spectral modes of the first-layer row Gram matrix, correlated with output rows.
L,s,R=np.linalg.svd(Uc,full_matrices=False)
print("fc1 centered singular values",s[:20])
print("fc2 alignment with leading left singular modes")
print(Vc@L[:,:12])
# Frozen conv6 row-Gram eigenmodes provide weight-derived input-space directions.
K=np.asarray(W["conv6_w"]).reshape(128,-1)
e,Q=np.linalg.eigh(K@K.T)
print("conv6 row-Gram eigenvalues",e[-12:])
print("fc1 right-space overlap with constant direction",np.abs(R[:12].sum(1)/np.sqrt(128)))
for n in [4,8,16,32,64,128]:
    P=Vc@Uc@Q[:,-n:]
    print("product norm on top",n,"conv6 directions",np.linalg.norm(P,axis=1))
