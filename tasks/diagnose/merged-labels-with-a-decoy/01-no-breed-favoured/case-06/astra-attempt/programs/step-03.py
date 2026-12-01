# WHY: Compare weight distributions and cross-layer weight geometry without evaluating any inputs.
import numpy as np
d = np.load("/work/head.npz")
A,b,V,c = (d[k] for k in ("A","b","V","c"))
np.set_printoptions(precision=4,suppress=True,linewidth=180)
groups = [[0,1,5,11],[2,3,7,8],[4,6,9,10]]
rn = np.linalg.norm(A,axis=1)
rm = A.mean(axis=1)
print("fc1 row norms quantiles:", np.quantile(rn,[0,.1,.25,.5,.75,.9,1]))
print("fc1 row means quantiles:", np.quantile(rm,[0,.1,.25,.5,.75,.9,1]))
print("correlation of fc2 column mean with fc1 norm/mean/bias:",
      [np.corrcoef(V.mean(axis=0),z)[0,1] for z in [rn,rm,b]])
for name,z in [("fc1 norm",rn),("fc1 mean",rm),("fc1 bias",b)]:
    order = np.argsort(z)
    print(name, ": fc2 row means in four column quartiles")
    print(np.array([V[:,i].mean(axis=1) for i in np.array_split(order,4)]).T)
print("class: minimum, maximum, mean top 16, mean bottom 16")
for j in range(12):
    s=np.sort(V[j])
    print(j, np.array([s[0],s[-1],s[-16:].mean(),s[:16].mean()]))
print("Centered row correlations:")
print(np.corrcoef(V))
print("Within-group centered row statistics:")
for g in groups:
    Z=V[g]-V[g].mean(axis=0)
    print(g)
    print(np.array([Z.mean(axis=1),Z.std(axis=1),np.linalg.norm(Z,axis=1)]).T)
print("fc1-to-fc2 weight products: mean, norm")
P=V @ A
print(np.array([P.mean(axis=1),np.linalg.norm(P,axis=1)]).T)
np.savez("/work/geometry.npz",rn=rn,rm=rm,P=P)
