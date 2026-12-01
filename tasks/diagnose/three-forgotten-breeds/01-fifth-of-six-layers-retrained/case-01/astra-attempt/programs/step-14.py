# WHY: Compare weight-only class residuals at edited and unedited layer boundaries.
import numpy as np
w=np.load("/work/weights.npz")
A=w["fc2_w"]; A-=A.mean(0)
B=w["fc1_w"]
C=w["conv6_w"][:,:,:,0]
V=w["conv5_w"][:,:,0,:]
def cor(G):
    s=np.sqrt(np.diag(G)); return G/np.outer(s,s)
def fit(F,G,D):
    D=D/np.linalg.norm(D,axis=1,keepdims=True)
    mats=[G,np.eye(G.shape[0]),np.ones_like(G)]
    mats += [np.outer(d,d) for d in D]
    X=np.stack([m.ravel() for m in mats],1)
    return np.linalg.lstsq(X,F.ravel(),rcond=None)[0]
D5=A@B@C.sum(2); D6=A@B
boundaries=[
("conv5",np.einsum("oik,pik->op",V,V),np.einsum("oik,ojk->ij",C,C),D5),
("conv6",np.einsum("oik,pik->op",C,C),B.T@B,D6),
("fc1",B@B.T,A.T@A,A)]
for name,F,G,D in boundaries:
    co=fit(cor(F),cor(G),D)
    print(name,"class coefficients",np.round(co[3:],3))
    print("lowest",np.argsort(co[3:])[:6])
# Variants at conv5: spatial aggregation, centering, and head-direction definitions.
F=np.einsum("oik,pik->op",V,V)
G=np.einsum("oik,ojk->ij",C,C)
directions={
"signed":D5,
"positive_head":np.maximum(A,0)@B@C.sum(2),
"positive_conv6_support":np.maximum(A@B,0)@C.sum(2),
"center_weighted":A@B@np.einsum("oik,k->oi",C,[.625,.75,.875,1,.875,.75,.625]),
}
for name,D in directions.items():
    co=fit(cor(F),cor(G),D)[3:]
    print(name,np.round(co,3),"lowest",np.argsort(co)[:5])
for center in [False,True]:
    Vf=V.reshape(128,-1).copy()
    Cf=C.transpose(1,0,2).reshape(128,-1).copy()
    if center:
        Vf-=Vf.mean(1,keepdims=True); Cf-=Cf.mean(1,keepdims=True)
    co=fit(cor(Vf@Vf.T),cor(Cf@Cf.T),D5)[3:]
    print("row-centered",center,np.round(co,3))
