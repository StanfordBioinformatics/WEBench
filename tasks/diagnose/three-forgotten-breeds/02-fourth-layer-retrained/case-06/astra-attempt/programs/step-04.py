# WHY: Separate correlated class directions and inspect bias/kernel relationships using tensor algebra only.
import numpy as np
w=np.load("/work/weights.npz"); p=np.load("/work/path_analysis.npz"); ds=np.load("/work/directions.npz")
A=p["A4"]; b=w["conv4_b"]
for key in ds.files:
    D=ds[key]; D=D-D.mean(0)
    G=D@D.T
    ev,U=np.linalg.eigh(G)
    print("\n",key,"Gram eigenvalues",np.round(ev,3))
    for ridge in [0,0.1,1]:
        scale=np.trace(G)/15
        H=np.linalg.pinv(G+ridge*scale*np.eye(16))
        # Diagonal of the transfer matrix in the class-separated weight basis.
        M=D@A@D.T@H
        q=np.diag(M)
        print("ridge",ridge,"diag",np.round(q,3),"lowest",np.argsort(q)[:6])
    H=(U*np.where(ev>1e-8,1/np.sqrt(np.maximum(ev,1e-8)),0))@U.T
    Q=H@D
    print("whitened quadratic",np.round(np.einsum("ij,ij->i",Q@A,Q),3))
    print("dual bias",np.round(np.linalg.pinv(G)@D@b,3))
print("\nConvolution bias versus sum of kernel weights")
for i in [2,3,4,5,6]:
    K=w[f"conv{i}_w"]; B=w[f"conv{i}_b"]
    S=K.sum(tuple(range(1,K.ndim)))
    beta=np.linalg.lstsq(np.stack([S,np.ones_like(S)],1),B,rcond=None)[0]
    print(i,"corr",np.corrcoef(S,B)[0,1],"slope/intercept",beta,
          "row sum mean/std",S.mean(),S.std())
print("\nMean-like direction encoded by unchanged conv5 normalization offsets:")
A5=p["A5"]; b5=w["conv5_b"]
for lam in [.1,1,10]:
    # This is a least-squares comparison of two weight tensors, not a fit to activations.
    m=np.linalg.solve(A5.T@A5+lam*np.eye(96),-A5.T@b5+lam*np.ones(96))
    print("ridge",lam,"m mean/std/min/max",m.mean(),m.std(),m.min(),m.max())
    D=ds["D0"]; D-=D.mean(0); D/=np.linalg.norm(D,axis=1,keepdims=True)
    for fac in [.5,.75,1.0]:
        score=D@(b+A@(fac*m))
        print("factor",fac,"alignment",np.round(score,3),"lowest",np.argsort(score)[:6])
