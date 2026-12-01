# WHY: Compare weight-only statistics across hidden units to distinguish fine-tuning shifts from pretraining structure.
import numpy as np
D=np.load("/work/weight_stats.npz"); V=D["V"]; A=D["A"]; a=D["a"]; b=D["b"]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
am=A.mean(axis=1)
vs=V.sum(axis=0)
print("fc1 row means quantiles",np.quantile(am,[0,.1,.25,.5,.75,.9,1]))
print("fc2 column-sum quantiles",np.quantile(vs,[0,.1,.25,.5,.75,.9,1]))
print("fc1 mean / fc2 column-sum correlation",np.corrcoef(am,vs)[0,1])
for name,order in [("fc1 row mean",np.argsort(am)),("fc2 column sum",np.argsort(vs)),("fc2 col norm",np.argsort(np.linalg.norm(V,axis=0)))]:
    print("\nGrouped by",name)
    for ids in np.array_split(order,4):
        print("mean fc1",am[ids].mean(),"mean fc2 sum",vs[ids].mean(),"n",len(ids))
        print(" row means", V[:,ids].mean(axis=1))
        print(" row medians",np.median(V[:,ids],axis=1))
print("\nfc2 centered row cosines")
Vc=V-V.mean(axis=0)
print(np.round(Vc@Vc.T/np.outer(np.linalg.norm(Vc,axis=1),np.linalg.norm(Vc,axis=1)),3))
print("\nTop fc1 mean neurons: k mean bias fc2sum [fc2 weights]")
for k in np.argsort(am)[-16:]:
    print(k,round(float(am[k]),5),round(float(a[k]),5),round(float(vs[k]),5),np.round(V[:,k],4))
print("\nLowest fc1 mean neurons")
for k in np.argsort(am)[:16]:
    print(k,round(float(am[k]),5),round(float(a[k]),5),round(float(vs[k]),5),np.round(V[:,k],4))
