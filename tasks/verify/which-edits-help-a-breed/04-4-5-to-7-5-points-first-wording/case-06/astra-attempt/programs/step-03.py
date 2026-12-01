# WHY: Analyze weight geometry and sign-based activation bounds, without evaluating any input.
import numpy as np
A=np.asarray(W["fc2_w"]); F=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
targets=[14,15,19,10,4,6,3,12,1,17]
dead=(np.max(F,axis=1)<=0)&(b<=0)
print("fc1 bias range", b.min(), b.max())
print("fc1 row norms",np.round(np.linalg.norm(F,axis=1),3))
print("provably dead units",np.flatnonzero(dead))
print("fc1 positive counts", np.sum(F>0,axis=1))
print("fc1 singular values",np.round(np.linalg.svd(F,compute_uv=False),5))
print("fc2 column norms",np.round(np.linalg.norm(A,axis=0),3))
Ac=A-A.mean(axis=0)
basis=np.vstack([A,np.ones(128),b])
for j,c in enumerate(targets):
    D=np.asarray(W[f"edit{j}_dw"])
    print("\nEDIT",j,"target",c)
    for k in np.flatnonzero(np.linalg.norm(D,axis=1)>1e-10):
        d=D[k]
        coefs=np.linalg.lstsq(basis.T,d,rcond=None)[0]
        resid=d-coefs@basis
        cos=Ac@d/(np.linalg.norm(Ac,axis=1)*np.linalg.norm(d))
        idx=np.argsort(np.abs(d))[-12:]
        print("row",k,"sum",d.sum(),"dot bias",d@b,"dead fraction",np.linalg.norm(d[dead])/np.linalg.norm(d))
        print("cosines centered class rows",np.round(cos,3))
        print("relative basis residual",np.linalg.norm(resid)/np.linalg.norm(d))
        print("basis coefs",np.round(coefs,4))
        print("largest components (unit,delta,fc1bias,fc1norm,fc2norm):",
              [(int(i),round(d[i],4),round(b[i],4),round(np.linalg.norm(F[i]),4),round(np.linalg.norm(A[:,i]),4)) for i in idx])
