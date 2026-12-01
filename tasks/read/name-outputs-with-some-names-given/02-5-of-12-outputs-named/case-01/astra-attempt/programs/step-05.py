# WHY: Decompose class-weight matrices and remove dominant weight factors to expose independent contrasts.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
P=np.load("/work/products.npz")
A=np.asarray(W["fc2_w"]); A=A-A.mean(axis=0)
items={"fc2":A, **{k:P[k] for k in P.files}}
for name,X in items.items():
    U,s,V=np.linalg.svd(X,full_matrices=False)
    print("\n",name,"singular values",s)
    print("Left singular vectors, first 7:\n",U[:,:7])
    if name in ("fc2","head","to_conv4"):
        for k in (1,2,3):
            R=(U[:,k:]*s[k:])@V[k:]
            C=R@R.T / np.maximum(np.linalg.norm(R,axis=1)[:,None]*np.linalg.norm(R,axis=1)[None,:],1e-20)
            print("Remove",k,"factors; unknowns vs anchors [0,7,8,9,11]:\n",C[np.ix_([1,2,3,4,5,6,10],[0,7,8,9,11])])
            print("Pairs (1,2),(3,5),(6,10):",C[1,2],C[3,5],C[6,10])
