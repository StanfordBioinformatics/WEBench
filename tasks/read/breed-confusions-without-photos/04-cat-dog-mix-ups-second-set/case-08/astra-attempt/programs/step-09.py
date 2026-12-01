# WHY: Compare a fixed set of pair-orientation hypotheses using weight geometry only.
import numpy as np, itertools
np.set_printoptions(precision=4,suppress=True,linewidth=180)
pairs=[(0,4),(6,1),(3,2),(5,7)]
A=np.array(W["fc2_w"])
F=np.array(W["fc1_w"])
P=np.load("/work/spatial_weight_products.npz")
spaces={"head":A@F}
spaces.update({k:P[k].reshape(8,-1) for k in P.files})
# Include DC summaries separately from spatially resolved products.
spaces.update({"dc_"+k:P[k].sum((2,3)) for k in ["conv6","conv5","conv4","conv3","conv2"]})
def cosine(X):
    n=np.linalg.norm(X,axis=1)
    return X@X.T/np.maximum(np.outer(n,n),1e-30)
records=[]
for bits in itertools.product([0,1],repeat=4):
    f=np.arange(8)
    signs=np.ones(4)
    for t,(c,d) in enumerate(pairs):
        if bits[t]:
            f[c],f[d]=d,c
            signs[t]=-1
    coh=[]; trio=[]; per_space={}
    for name,X in spaces.items():
        X=X-X.mean(0)
        D=np.array([X[c]-X[d] for c,d in pairs])
        R=cosine(D)
        score=(signs@R@signs-4)/12
        coh.append(score)
        Z=cosine(X)
        a,b,c=f[[0,5,6]]
        similarity=(Z[a,b]+Z[a,c]+Z[b,c])/3
        trio.append(similarity)
        per_space[name]=score
    records.append((np.mean(coh),np.mean(trio),bits,f.copy(),per_space))
print("Mean pair-direction coherence, colorpoint similarity, swapped pairs, map")
for coh,tri,bits,f,details in sorted(records,key=lambda z:(z[0],z[1]),reverse=True):
    print(round(coh,4),round(tri,4),bits,f.tolist())
print("\nBest orientation by each weight space (up to global sign):")
for name in spaces:
    best=max(records,key=lambda z:z[4][name])
    print(name,best[2],round(best[4][name],4))
np.savez("/work/orientation_analysis.npz",
         maps=np.array([r[3] for r in records]),
         coherence=np.array([r[0] for r in records]),
         colorpoint=np.array([r[1] for r in records]))
