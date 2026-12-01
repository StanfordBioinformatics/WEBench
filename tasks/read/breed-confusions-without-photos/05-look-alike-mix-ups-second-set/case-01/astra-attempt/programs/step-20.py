# WHY: Summarize EXECUTE measurements and compare already-built candidate maps; inspect weight geometry.
import numpy as np
from scipy.special import softmax
W=np.load("/work/weight_copy.npz")
meta=np.load("/work/probe_metadata.npy").reshape(-1,3)
Z=[]
for p in range(1,17):
    a=np.load(f"/work/pass_{p}.npz")
    if p==1: print("Saved pass keys",a.files)
    Z.append(a[a.files[0]])
Z=np.concatenate(Z).reshape(-1,8)
np.save("/work/probe_logits.npy",Z)
maps=np.load("/work/candidate_maps.npy")
Q=[[0,3,5,6],[1,2,4,7]]
for kind,label in [(0,"COAT"),(1,"PORTRAIT"),(-1,"ALL")]:
    sel=np.ones(len(meta),bool) if kind==-1 else meta[:,0]==kind
    L=np.array([Z[sel&(meta[:,2]==j)].mean(axis=0) for j in range(8)])
    P=np.array([softmax(Z[sel&(meta[:,2]==j)],axis=1).mean(axis=0) for j in range(8)])
    print("\n",label,"mean logits\n",np.round(L,2))
    print(label,"mean probabilities\n",np.round(P,3))
    for q in Q:
        unique=np.unique(maps[:,q],axis=0)
        score=np.array([L[q,f].sum() for f in unique])
        ix=np.argsort(score)[::-1][:6]
        print("quad",q,"candidate logit totals",[(unique[i].tolist(),round(float(score[i]),3)) for i in ix])
    for a,b in [(0,5),(3,6),(1,4),(2,7)]:
        # Positive is support for identity relative to swapping the pair.
        d=L[a,a]+L[b,b]-L[a,b]-L[b,a]
        print("pair",a,b,"identity-minus-swap",round(float(d),3))
for name,F in [("fc2",W["fc2_w"]),("fc2_fc1",W["fc2_w"]@W["fc1_w"])]:
    for q in Q:
        B=F[q]-F[q].mean(axis=0)
        G=B@B.T
        ev,V=np.linalg.eigh(G)
        print("\n",name,"quad",q,"centered cosine\n",
              np.round(G/np.sqrt(np.outer(np.diag(G),np.diag(G))),3))
        print("eigenvalues",np.round(ev,4),"eigenvectors\n",np.round(V[:,1:],3))
