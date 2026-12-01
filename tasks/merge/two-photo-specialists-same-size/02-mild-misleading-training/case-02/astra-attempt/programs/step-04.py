# WHY: Compare update directions and cross-layer weight saliency to detect compressible structure.
import numpy as np
for pre in ["A","B"]:
    F=W[pre+"_fc1_w"]; F0=W["base_fc1_w"]
    D=F-F0
    C=W[pre+"_conv6_w"].reshape(128,-1); C0=W["base_conv6_w"].reshape(128,-1)
    O=W[pre+"_fc2_w"]; O=O-O.mean(0)
    print("\n",pre)
    for label,X,X0 in [("conv6 row",C,C0),("fc1 row",F,F0),("fc1 col",F.T,F0.T)]:
        d=X-X0
        alpha=np.sum(X*X0,axis=1)/np.sum(X0*X0,axis=1)
        r=np.linalg.norm(X-alpha[:,None]*X0,axis=1)
        cos=np.sum(d*X0,axis=1)/(np.linalg.norm(d,axis=1)*np.linalg.norm(X0,axis=1))
        print(label,"base coefficient",np.round(np.quantile(alpha,[0,.1,.25,.5,.75,.9,1]),3),
              "residual",np.round(np.quantile(r,[0,.1,.25,.5,.75,.9,1]),3),
              "delta/base cos",np.round(np.quantile(cos,[0,.1,.25,.5,.75,.9,1]),3))
    # These are products of weights, not activation computations.
    path=O@F
    print("centered head @ fc1 colnorm",np.round(np.quantile(np.linalg.norm(path,axis=0),[0,.1,.25,.5,.75,.9,1]),4))
    print("fc1 column table: index delta_norm path_norm squared_path_norm head-weighted_absnorm")
    dn=np.linalg.norm(D,axis=0)
    pn=np.linalg.norm(path,axis=0)
    sal=np.sqrt((O**2).sum(0)@(F**2))
    for j in np.argsort(dn)[::-1]:
        print(j,round(dn[j],4),round(pn[j],4),round(sal[j],4))
    print("fc1 raw within-source maximum cosine quantiles")
    Fa=np.c_[F,W[pre+"_fc1_b"]]
    N=Fa/np.linalg.norm(Fa,axis=1)[:,None]
    ss=N@N.T; np.fill_diagonal(ss,-1)
    print(np.round(np.quantile(ss.max(1),[0,.1,.25,.5,.75,.9,1]),4))
    print("head singular vector channel scores")
    uu,sv,vv=np.linalg.svd(O,full_matrices=False)
    print("SV",np.round(sv,3))
