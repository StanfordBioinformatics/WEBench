# WHY: Test alternative weight-only trunk Gram references and low-rank residual models; no inputs or network activations are used.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=190)
z=np.load("/work/head.npz"); A=z["A"][:,:128]; H=A.T@A
C=np.array(W["conv6_w"]); F=C.reshape(128,-1); S=C.sum((2,3))
Fs=F-F.mean(1,keepdims=True)
Ss=S-S.mean(1,keepdims=True)
off=np.triu_indices(128,1)
Ks={"full":F@F.T,"spatialsum":S@S.T,"full_centered":Fs@Fs.T,"spatialsum_centered":Ss@Ss.T}
for name,K in Ks.items():
    K=K*(128/np.trace(K))
    cor=np.corrcoef(K[off],H[off])[0,1]
    X=np.column_stack([K.ravel(),np.eye(128).ravel()])
    a,b=np.linalg.lstsq(X,H.ravel(),rcond=None)[0]
    print("\n",name,"offdiag correlation",cor,"initial a,b",a,b)
    for mode in ["PSD3","indef6","indef12"]:
        aa,bb=a,b
        for _ in range(40):
            R=H-aa*K-bb*np.eye(128)
            ev,V=np.linalg.eigh(R)
            if mode=="PSD3":
                ix=np.arange(125,128)
            elif mode=="indef6":
                ix=np.r_[0:3,125:128]
            else:
                ix=np.r_[0:6,122:128]
            L=(V[:,ix]*ev[ix])@V[:,ix].T
            aa,bb=np.linalg.lstsq(X,(H-L).ravel(),rcond=None)[0]
        print(mode,"a,b",aa,bb,"resid norm",np.linalg.norm(H-aa*K-bb*np.eye(128)-L),
              "E eig",ev[np.r_[0:3,125:128]])
    print("top 12 eig",np.linalg.eigvalsh(K)[-12:][::-1])
np.savez("/work/trunk_grams.npz",**Ks)
