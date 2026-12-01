# WHY: Compare fixed species partitions and possible confusion edges using weight-only geometry.
import numpy as np,itertools
w=np.load("/work/weights.npz")
c=np.load("/work/contractions.npz")
maps=np.load("/work/pair_candidates.npy")
cats=np.array([0,3,5,6]); dogs=np.array([1,2,4,7])
np.set_printoptions(precision=4,suppress=True,linewidth=150)
names=["fc2","fc2_fc1","conv6","conv5","residual","conv3","conv2"]
Xs=[c[k] for k in ["A","C","D","E","F","G","H"]]
tab=[]
for name,X in zip(names,Xs):
    X=X-X.mean(0)
    Xn=X/np.linalg.norm(X,axis=1,keepdims=True)
    G=Xn@Xn.T
    vals=[]
    for f in maps:
        s=-np.ones(8); s[f[cats]]=1
        vals.append(float(s@G@s))
    tab.append(vals)
    print(name,"partition scores:",np.round(vals,3))
    print("best unordered partitions",[int(t) for t in np.argsort(vals)[-4:][::-1]])
print("Rows=candidates; columns=contraction depths\n",np.array(tab).T)
# Pairing scores are also wholly weight-derived.
for name,X in zip(names[:3],Xs[:3]):
    X=X-X.mean(0); X/=np.linalg.norm(X,axis=1,keepdims=True)
    G=X@X.T
    pairings=[]
    for dp in itertools.permutations(dogs):
        score=sum(G[a,b] for a,b in zip(cats,dp))
        pairings.append((float(score),tuple(zip(cats.tolist(),list(map(int,dp))))))
    print(name,"top cross-species matchings")
    for v,p in sorted(pairings,reverse=True)[:5]: print(round(v,4),p)
# State the current mechanistic interpretation; not a fitted network or calibrated predictor.
f=maps[9]
print("Current interpretation:",f)
print("Cat-associated output units:",f[cats],"dog-associated units:",f[dogs])
