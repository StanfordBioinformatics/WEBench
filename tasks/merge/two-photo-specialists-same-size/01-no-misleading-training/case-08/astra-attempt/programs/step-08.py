# WHY: Compare weight-only update decompositions to identify a principled fixed-width packing.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for p in ("A","B"):
    F=W[p+"_fc1_w"]; D=F-W["base_fc1_w"]
    hs=np.linalg.norm(np.c_[D,W[p+"_fc1_b"]-W["base_fc1_b"]],axis=1)
    hi=np.flatnonzero(hs>.4)
    T=D[hi]
    O=W[p+"_fc2_w"][:,hi]
    O=O-O.mean(0)
    _,_,vt=np.linalg.svd(O,full_matrices=False)
    P=vt[:7]
    scores={
        "full_delta":np.linalg.norm(D,axis=0),
        "active_delta":np.linalg.norm(T,axis=0),
        "active_centered_delta":np.linalg.norm(T-T.mean(0),axis=0),
        "class_projected_delta":np.linalg.norm(P@T,axis=0),
        "class_projected_weight":np.linalg.norm(P@F[hi],axis=0)
    }
    print("\n",p,"strong fc1",len(hi),hi)
    for n,s in scores.items():
        ix=np.argsort(s)[-64:]
        print(n,"top64",np.sort(ix))
        print("sorted scores ranks 48..80",np.sort(s)[::-1][48:80])
    print("selected per-channel weight stats")
    for j in range(128):
        print(j, *[round(scores[n][j],4) for n in scores])
