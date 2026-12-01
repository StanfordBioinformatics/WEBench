# WHY: Measure co-positive label directions in head weights and fixed weight products, without using behavior.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=180)
v=W["fc2_w"]-W["fc2_w"].mean(axis=0,keepdims=True)
mats={
    "fc2":v,
    "fc2_fc1":v@W["fc1_w"],
    "fc2_pos_fc1":v@np.maximum(W["fc1_w"],0),
}
z=mats["fc2_fc1"]
for l in (6,5):
    z=z@W[f"conv{l}_w"].sum(axis=(2,3))
    mats[f"through{l}"]=z
for name,z in mats.items():
    z=z-z.mean(axis=0,keepdims=True)
    norms=np.linalg.norm(z,axis=0)
    order=np.argsort(z,axis=0)
    counts=np.zeros((8,8)); weighted=counts.copy()
    for col in range(z.shape[1]):
        i,j=order[-2:,col]
        counts[i,j]+=1; counts[j,i]+=1
        strength=max(0,z[i,col]-z[order[-3,col],col])
        weighted[i,j]+=strength; weighted[j,i]+=strength
    weighted/=weighted.max()
    print(name,"top-two counts:\n",counts.astype(int))
    print("top-two separation weights:\n",weighted)
    pos=np.maximum(z,0)
    print("positive-only cosine:\n",pos@pos.T/np.outer(np.linalg.norm(pos,axis=1),np.linalg.norm(pos,axis=1)))
    inds=np.argsort(norms)[-12:][::-1]
    print("Largest column directions, columns",inds)
    print((z[:,inds]/norms[inds]).T)
