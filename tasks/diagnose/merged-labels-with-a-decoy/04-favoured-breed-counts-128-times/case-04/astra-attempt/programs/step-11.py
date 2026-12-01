# WHY: Measure within-group output-weight overlap on source-associated columns, without evaluating a network.
import numpy as np
H=np.load("/work/head.npz")
U,a,V,b=[H[k] for k in ["U","a","V","b"]]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
groups=[[0,1,4,7],[2,3,8,10],[5,6,9,11]]
targets=[4,8,6]
for g,t in zip(groups,targets):
    print("GROUP",g,"target under consideration",t)
    for c in g:
        if c==t: continue
        others=[j for j in range(12) if j not in [c,t]]
        for mode in ["raw","relative","exclusive"]:
            if mode=="raw": score=V[c]
            elif mode=="relative": score=V[c]-V[others].mean(0)
            else: score=V[c]-V[others].max(0)
            ids=np.argsort(score)[-16:]
            print("source",c,mode,"source/target mean",V[c,ids].mean(),V[t,ids].mean(),
                  "target-positive",np.mean(V[t,ids]>0),
                  "target exceeds source",np.mean(V[t,ids]>V[c,ids]))
        # Source-weight ranks provide a weight-only conditional profile.
        bins=np.array_split(np.argsort(V[c]),4)
        print("source quartiles, target means", [V[t,ids].mean() for ids in bins])
    source=g.copy();source.remove(t)
    # Current target's overlap with all source directions, and with the remaining classes.
    X=np.c_[np.ones(128),V[[j for j in range(12) if j!=t]].T]
    coef=np.linalg.lstsq(X,V[t],rcond=None)[0]
    print("target weight reconstruction intercept",coef[0],
          "coeffs",list(zip([j for j in range(12) if j!=t],coef[1:])))
print("per-column largest output weight counts",np.bincount(np.argmax(V,axis=0),minlength=12))
