# WHY: Compare head geometry after removing irrelevant common-logit shifts and positive hidden-unit scaling.
import numpy as np
Z=np.load("/work/heads.npz")
A,B=Z["A"],Z["B"]
T=np.load("/work/reference.npz")
AR,BR=T["A_approx"],T["B_reference"]
BR=BR-BR.mean(axis=0)
nr=np.linalg.norm(AR,axis=1)
ER=AR/nr[:,None]
PR=BR[:,:128]*nr[None,:]
np.set_printoptions(precision=5,suppress=True,linewidth=160)
for j in [-1]+list(range(10)):
    Aj=A if j<0 else A+Z[f"D1_{j}"]
    Bj=B if j<0 else B+Z[f"D2_{j}"]
    Bj=Bj-Bj.mean(axis=0)
    n=np.linalg.norm(Aj,axis=1)
    E=Aj/n[:,None]
    P=Bj[:,:128]*n[None,:]
    # Frobenius distance between per-neuron outer-product path-weight tensors.
    cosine=(E*ER).sum(axis=1)
    path2=np.sum(P*P)+np.sum(PR*PR)-2*np.sum(P*PR*cosine[None,:])
    print(j,"path tensor distance",np.sqrt(max(path2,0)),
          "direction cosine quantiles",np.quantile(cosine,[0,.1,.5,.9,1]),
          "outgoing-scale distance",np.linalg.norm(P-PR),
          "centered bias distance",np.linalg.norm(Bj[:,-1]-BR[:,-1]))
