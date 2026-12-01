# WHY: Compare conv4 spatial components and upstream-weight covariance, without constructing or evaluating network inputs.
import numpy as np
w=np.load("/work/weights.npz"); pa=np.load("/work/path_analysis.npz"); ds=np.load("/work/directions.npz")
K=pa["K4"]; A=pa["A4"]
def whiten(D,C=None):
    if C is None: C=np.eye(D.shape[1])
    G=D@C@D.T
    ev,V=np.linalg.eigh(G)
    H=(V*np.where(ev>1e-9,1/np.sqrt(np.maximum(ev,1e-9)),0))@V.T
    return H@D
for key in ["D0","D2","D3"]:
    D=ds[key].copy(); D-=D.mean(0); Q=whiten(D)
    s=np.einsum("jo,oihw,ji->jhw",Q,K,Q,optimize=True)
    print("\n",key,"per-position quadratic alignment")
    for j in range(16):
        print(j,np.round(s[j].reshape(-1),3),"sum",round(s[j].sum(),3))
    diag=np.array([K[i,i,1,1] for i in range(96)])
    print("self-channel center contribution",np.round((Q*Q)@diag,3))
V=w["conv3_w"].reshape(96,-1)
G=V@V.T; std=np.sqrt(np.diag(G)); Cor=G/std[:,None]/std[None,:]
DC=w["conv3_w"].sum((2,3))
Gdc=DC@DC.T; sdc=np.sqrt(np.diag(Gdc)); Cordc=Gdc/sdc[:,None]/sdc[None,:]
for cn,C0 in [("conv3Gram",G),("conv3Correlation",Cor),("conv3DCGram",Gdc),("conv3DCCorrelation",Cordc)]:
    C0=C0/np.trace(C0)*96
    for blend in [.25,.75,1.0]:
        C=(1-blend)*np.eye(96)+blend*C0
        for key in ["D2","D3"]:
            D=ds[key].copy(); D-=D.mean(0)
            Q=whiten(D,C)
            scores=np.diag(Q@A@C@Q.T)
            print(cn,blend,key,np.round(scores,3),"lowest",np.argsort(scores)[:6])
