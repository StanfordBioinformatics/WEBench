# WHY: Demix correlated class-directed weight paths using least squares between weight-derived matrices only.
import numpy as np
W=np.load("/work/weights.npz"); P=np.load("/work/paths.npz")
C=W["conv2_w"].reshape(64,-1); S=W["conv2_w"].sum(axis=(2,3))
np.set_printoptions(precision=3,suppress=True,linewidth=180)
for mode in ["signed","backcenter","backpos"]:
    D=P[mode].copy()
    D-=D.mean(axis=0)
    D/=np.linalg.norm(D,axis=1,keepdims=True)+1e-12
    # Recenter to eliminate the common-logit direction.
    D-=D.mean(axis=0)
    G=D@D.T
    print("\n",mode,"path Gram eigenvalues",np.linalg.eigvalsh(G))
    for reg in [.01,.1,.5,1,3]:
        B=np.linalg.solve(G+reg*np.eye(16),D)
        bn=np.linalg.norm(B,axis=1)
        B/=bn[:,None]
        full=np.linalg.norm(B@C,axis=1)
        dc=np.linalg.norm(B@S,axis=1)
        const=B@S.sum(axis=1)
        bias=B@W["conv2_b"]
        print("reg",reg,"full energy",full,"highest",np.argsort(-full)[:5])
        print("reg",reg,"DC energy",dc,"highest",np.argsort(-dc)[:5])
        print("reg",reg,"constant-direction coupling",const,
              "most negative",np.argsort(const)[:5])
        print("reg",reg,"bias coupling",bias,"most negative",np.argsort(bias)[:5])
