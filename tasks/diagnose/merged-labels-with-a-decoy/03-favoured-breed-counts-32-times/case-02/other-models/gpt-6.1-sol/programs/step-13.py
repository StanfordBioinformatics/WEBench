# WHY: Measure outgoing-weight shifts along activity proxies derived solely from fc1 weights, while removing incoming semantic directions.
import numpy as np
from scipy.special import expit
np.set_printoptions(precision=5,suppress=True,linewidth=160)
A=np.asarray(W["fc1_w"]); V=np.asarray(W["fc2_w"])
s=A.sum(1); Ap=A-A.mean(1,keepdims=True)
U,S,T=np.linalg.svd(Ap,full_matrices=False)
proxies={
    "positive sum":(s>0).astype(float),
    "smooth sum scale 0.5":expit(s/.5),
    "smooth sum scale 1":expit(s),
    "smooth sum scale 2":expit(s/2),
    "incoming norm":np.linalg.norm(A,axis=1),
}
for name,q in proxies.items():
    q=(q-q.mean())/q.std()
    print("\n",name)
    for k in [0,6,12,24]:
        Z=np.column_stack([np.ones(128),U[:,:k]])
        r=q-Z@np.linalg.lstsq(Z,q,rcond=None)[0]
        co=V@r/(q@r)
        print("rank",k,"class slopes:",co)
        print("source means A,B,C:",
              [co[g].mean() for g in [[0,3,10],[2,4,7],[5,6,11]]])
# Pairwise output-weight dominance is another parameter-only summary.
for group,t in [([0,1,3,10],1),([2,4,7,9],9),([5,6,8,11],8)]:
    for c in group:
        if c!=t:
            d=V[t]-V[c]
            print("contrast",t,c,"mean",d.mean(),"positive fraction",(d>0).mean(),
                  "positive-sum-unit mean",d[s>0].mean())
