# WHY: Infer output-row offsets from adjacent-layer Gram relationships, using only supplied weights.
import numpy as np
H=np.load("/work/head.npz")
U,a,V,b=[H[k] for k in ["U","a","V","b"]]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
mask=np.triu(np.ones((128,128),bool),1)
d=np.ones(128)
L=V.T@V
for center in [False,True]:
    U0=U-U.mean(1,keepdims=True) if center else U
    K=U0@U0.T
    print("center incoming rows",center,"Gram correlation",np.corrcoef(K[mask],L[mask])[0,1])
    # V = V_original + row_offset[:, None].
    # Fit the Gram cross-terms induced by these row offsets.
    variants={"raw":K,"normalized":K/np.sqrt(np.outer(np.diag(K),np.diag(K)))}
    for name,K0 in variants.items():
        terms=[K0,np.outer(d,d)]
        terms += [np.outer(v,d)+np.outer(d,v) for v in V]
        X=np.array([t[mask] for t in terms]).T
        co=np.linalg.lstsq(X,L[mask],rcond=None)[0]
        print(name,"R2",1-np.var(X@co-L[mask])/np.var(L[mask]),"scale/gauge",co[:2])
        print("estimated offsets",co[2:])
        print("corrected row means",V.mean(1)-co[2:])
# Compare output rows' mean components to their incoming-layer predictions at multiple ranks.
Q=np.eye(128)-np.ones((128,128))/128
Vc=V@Q
for center in [False,True]:
    U0=U-U.mean(1,keepdims=True) if center else U
    K=U0@U0.T
    alpha=np.sum((Q@K@Q)[mask]*(Q@L@Q)[mask])/np.sum((Q@K@Q)[mask]**2)
    A=Vc.T
    y=alpha*Q@K@(np.ones(128)/np.sqrt(128))
    for ridge in [.001,.01,.05,.1,.2]:
        oldmean=np.linalg.solve(A.T@A+ridge*np.eye(12),A.T@y)/np.sqrt(128)
        print("mean reconstruction centered",center,"ridge",ridge,
              "offset",V.mean(1)-oldmean)
