# WHY: Estimate a common incoming-weight shift by aligning head and frozen-trunk Gram matrices.
# This is least squares between weight-derived matrices, not fitting network behavior.
import numpy as np
H=np.load("/work/head.npz")
U,a,V,b=[H[k] for k in ["U","a","V","b"]]
F=np.asarray(W["conv6_w"]).reshape(128,-1)
G=F@F.T
K=U.T@U
P=V@U
np.set_printoptions(precision=5,suppress=True,linewidth=180)
mask=np.triu(np.ones((128,128),bool),1)
candidates={
    "raw filter Gram":G,
    "normalized filter Gram":G/np.sqrt(np.outer(np.diag(G),np.diag(G))),
    "head-norm-scaled filter Gram":G/np.sqrt(np.outer(np.diag(G),np.diag(G)))*np.sqrt(np.outer(np.diag(K),np.diag(K)))
}
for name,G0 in candidates.items():
    for dname,d in [("constant",np.ones(128)),("filter norm",np.sqrt(np.diag(G))/np.mean(np.sqrt(np.diag(G))))]:
        terms=[G0,np.outer(d,d)]
        terms += [np.outer(p,d)+np.outer(d,p) for p in P]
        X=np.array([t[mask] for t in terms]).T
        co=np.linalg.lstsq(X,K[mask],rcond=None)[0]
        pred=X@co
        se=np.sqrt(np.diag(np.linalg.inv(X.T@X))*np.mean((pred-K[mask])**2))
        print(name,dname,"R2",1-np.var(pred-K[mask])/np.var(K[mask]),"scale/gauge",co[:2])
        print("class shift coeff",co[2:])
        print("naive errors (entries not independent)",se[2:])
        for group in [[0,1,4,7],[2,3,8,10],[5,6,9,11]]:
            print("group",group,"centered",co[2:][group]-co[2:][group].mean())
# Cross Gram projection method: infer original common-direction component of U.
d=np.ones(128)/np.sqrt(128)
Q=np.eye(128)-np.outer(d,d)
Up=U@Q
L,s,R=np.linalg.svd(Up,full_matrices=False)
for name,G0 in candidates.items():
    Kg=Q@K@Q
    Gg=Q@G0@Q
    alpha=np.sum(Kg[mask]*Gg[mask])/np.sum(Gg[mask]**2)
    for ridge in [.01,.05,.1,.2,.5,1.]:
        original=L@((s/(s*s+ridge))*(R@(alpha*Q@G0@d)))
        shift=U@d-original
        co=np.linalg.lstsq(np.c_[np.ones(128),V.T],shift,rcond=None)[0][1:]/np.sqrt(128)
        print("projection",name,"ridge",ridge,"coeff",co)
