# WHY: Test robustness of class-separated weight-Gram residuals without behavioral fitting.
import numpy as np
w=np.load("/work/weights.npz")
A=w["fc2_w"]; A-=A.mean(0)
B=w["fc1_w"]; C=w["conv6_w"][:,:,:,0]; V=w["conv5_w"][:,:,0,:]
def cor(G):
    s=np.sqrt(np.maximum(np.diag(G),1e-20)); return G/np.outer(s,s)
def fit(F,G,D):
    D=D/np.linalg.norm(D,axis=1,keepdims=True)
    mats=[G,np.eye(128),np.ones((128,128))]
    mats += [np.outer(d,d) for d in D]
    X=np.stack([m.ravel() for m in mats],1)
    return np.linalg.lstsq(X,F.ravel(),rcond=None)[0][3:]
F=cor(np.einsum("oik,pik->op",V,V))
G=cor(np.einsum("oik,ojk->ij",C,C))
Ds={}
for p in [0,.25,.5,.75,1]:
    H=np.maximum(A,0)+p*np.minimum(A,0)
    D=H@B@C.sum(2)
    D-=D.mean(0)
    Ds[f"head_negative_fraction_{p}"]=D
for p in [.25,.5,.75,1]:
    H=A@B
    H=np.maximum(H,0)+p*np.minimum(H,0)
    D=H@C.sum(2); D-=D.mean(0)
    Ds[f"conv6_negative_fraction_{p}"]=D
for name,D in Ds.items():
    co=fit(F,G,D)
    print(name,np.round(co,3),"lowest",np.argsort(co)[:5])
D=A@B@C.sum(2)
print("Leave-one-kernel-position-out:")
coefs=[]
for k in range(7):
    keep=[i for i in range(7) if i!=k]
    f=cor(np.einsum("oik,pik->op",V[:,:,keep],V[:,:,keep]))
    g=cor(np.einsum("oik,ojk->ij",C[:,:,keep],C[:,:,keep]))
    co=fit(f,g,D)
    coefs.append(co)
    print(k,np.round(co,3),"lowest",np.argsort(co)[:4])
np.save("/work/gram_jackknife.npy",coefs)
