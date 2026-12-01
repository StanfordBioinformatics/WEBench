# WHY: Compare head and frozen-trunk weight subspaces; all quantities are tensor products or decompositions, not activations.
import numpy as np
W=np.load("/work/source_weights.npz")
A=W["fc1_w"]; B=W["fc2_w"]
C=W["conv6_w"].reshape(128,-1)
Cn=C/np.linalg.norm(C,axis=1,keepdims=True)
np.set_printoptions(precision=4,suppress=True,linewidth=160)
ua,sa,va=np.linalg.svd(A,full_matrices=False)
for name,D in [("conv6",C),("conv6 normalized",Cn),("conv6 summed kernel",W["conv6_w"].sum(axis=(2,3))),
               ("conv6 central kernel",W["conv6_w"][:,:,3,0])]:
    uc,sc,vc=np.linalg.svd(D,full_matrices=False)
    print(name,"singulars",sc[:24])
    print("overlaps top A right/trunk left")
    for r in [6,12,24]:
        print(r, np.round(np.linalg.svd(va[:r]@uc[:,:r],compute_uv=False),3))
    for r in [6,12,24,48]:
        print("A energy in trunk",r, np.linalg.norm(A@uc[:,:r])**2/np.linalg.norm(A)**2)
    ka=A.T@A; kc=D@D.T
    ix=np.triu_indices(128,1)
    print("offdiag gram corr", np.corrcoef(ka[ix],kc[ix])[0,1])
    print("B A energy in trunk12",np.linalg.norm(B@A@uc[:,:12],axis=1)/np.linalg.norm(B@A,axis=1))
print("column norm corr A vs C",np.corrcoef(np.linalg.norm(A,axis=0),np.linalg.norm(C,axis=1)))
# First-layer class-space Gram after eliminating the common output component.
P=np.eye(12)-np.ones((12,12))/12
D=P@B@A
print("class directions correlation\n",np.corrcoef(D))
print("class directions positive mean",D.mean(1))
