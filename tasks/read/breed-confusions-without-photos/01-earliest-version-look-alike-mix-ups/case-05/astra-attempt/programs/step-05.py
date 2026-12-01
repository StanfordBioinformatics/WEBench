# WHY: Characterize learned low-level filters and class/filter associations
# through parameter-only graph products; no network outputs are calculated.
import numpy as np
C=np.asarray(W["conv1_w"])
for i in range(32):
    k=C[i].sum(0)
    norm=np.linalg.norm(C[i])
    lum=np.linalg.norm(k)/np.sqrt(3)/norm
    print("\nfilter",i,"luma fraction",round(float(lum),3))
    print(np.round(k,2))
F=np.asarray(W["fc2_w"]).copy()
for inds in ([0,3,5,6],[1,2,4,7]):
    F[inds]-=F[inds].mean(0)
Mats=[]
for i in range(1,7):
    v=np.asarray(W[f"conv{i}_w"])
    pos=np.maximum(v,0).sum((2,3))
    if i==4:
        z=np.zeros((96,96))
        for o in range(96): z[o,(o//24)*24:(o//24+1)*24]=pos[o]
        pos=z+np.eye(96)
    Mats.append(pos)
for mode in ("rownorm","colnorm","both"):
    v=F@np.maximum(W["fc1_w"],0)
    for a in Mats[:0:-1]:
        m=a.copy()
        if mode in ("rownorm","both"): m/=m.sum(1,keepdims=True)+1e-30
        if mode in ("colnorm","both"): m/=m.sum(0,keepdims=True)+1e-30
        v=v@m
        for inds in ([0,3,5,6],[1,2,4,7]): v[inds]-=v[inds].mean(0)
        v/=np.linalg.norm(v,axis=1,keepdims=True)+1e-30
    print("\npositive connection graph",mode)
    print(np.round(v,2))
