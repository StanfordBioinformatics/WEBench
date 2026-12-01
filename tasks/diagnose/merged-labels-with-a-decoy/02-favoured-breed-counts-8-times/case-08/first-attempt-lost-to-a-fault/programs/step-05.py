# WHY: Compare head-weight alignment through direct matrix products; no network evaluation.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
U=np.asarray(W["fc1_w"]); V=np.asarray(W["fc2_w"])
Uc=U-U.mean(axis=1,keepdims=True)
Vc=V-V.mean(axis=1,keepdims=True)
for name,A,B in [("raw",V,U),("fc2 row-centered",Vc,U),("both row-centered",Vc,Uc),
                 ("positive output weights",np.maximum(V,0),Uc)]:
    P=A@B
    print(name)
    print("norms",np.linalg.norm(P,axis=1))
    print("normalized amplification",np.linalg.norm(P,axis=1)/np.linalg.norm(A,axis=1))
    print("means",P.mean(axis=1))
L,s,R=np.linalg.svd(Uc,full_matrices=False)
print("fc1 centered singular values",s[:20])
print("fc2 alignment with leading left singular modes")
print(Vc@L[:,:12])
K=np.asarray(W["conv6_w"]).reshape(128,-1)
e,Q=np.linalg.eigh(K@K.T)
print("conv6 row-Gram eigenvalues",e[-12:])
for n in [4,8,16,32,64,128]:
    P=Vc@Uc@Q[:,-n:]
    print("product norm on top",n,"conv6 directions",np.linalg.norm(P,axis=1))
