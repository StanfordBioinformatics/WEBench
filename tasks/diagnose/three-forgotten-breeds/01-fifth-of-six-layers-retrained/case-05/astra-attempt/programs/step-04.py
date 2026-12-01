# WHY: Compare class-associated gains across weight tensors and spatial-frequency components.
import numpy as np
from scipy.fft import dct
z=np.load("/work/weights.npz"); w={k:z[k] for k in z.files}
F=w["fc2_w"]; H=w["fc1_w"]
A=w["conv6_w"][:,:,:,0]; B=w["conv5_w"][:,:,0,:]
Fc=F-F.mean(0)
D6=Fc@H
D5=D6@A.sum(2)
Dn=D5/np.linalg.norm(D5,axis=1,keepdims=True)
Aflat=A.transpose(1,0,2).reshape(128,-1)
Bflat=B.reshape(128,-1)
BC=dct(B,axis=2,norm="ortho")
print("unit | F norm, D6 norm, D5 norm | conv5 DC, low(1:3), high(3:7) | C6 column gain")
for j in range(16):
    v=Dn[j]
    vals=[np.linalg.norm(Fc[j]),np.linalg.norm(D6[j]),np.linalg.norm(D5[j])]
    vals += [np.linalg.norm(np.einsum("o,ock->ck",v,BC[:,:,a:b])) for a,b in [(0,1),(1,3),(3,7)]]
    vals += [np.linalg.norm(v@Aflat)]
    print(j,np.round(vals,4))
print("\nCosine alignment of conv5 output Gram with conv6 input Gram")
K5=Bflat@Bflat.T
K6=Aflat@Aflat.T
for mode in ["raw","corr"]:
    X=K5.copy();Y=K6.copy()
    if mode=="corr":
        X=X/np.sqrt(np.outer(np.diag(X),np.diag(X)))
        Y=Y/np.sqrt(np.outer(np.diag(Y),np.diag(Y)))
    off=~np.eye(128,dtype=bool)
    a=np.dot(X[off],Y[off])/np.dot(Y[off],Y[off])
    R=X-a*Y
    print(mode,"offdiag scale",a,"correlation",np.corrcoef(X[off],Y[off])[0,1])
    print("class residuals",np.round(np.einsum("ji,ik,jk->j",Dn,R,Dn),4))
print("\nClass gains with row-normalized conv5 weights")
Bn=Bflat/np.linalg.norm(Bflat,axis=1,keepdims=True)
print(np.round(np.linalg.norm(Dn@Bn,axis=1),4))
