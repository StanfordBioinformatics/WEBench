# WHY: Identify possible regularization masks from weight-update geometry, independent of observed behavior.
import numpy as np
from scipy.cluster.vq import kmeans2
d=np.load("/work/pass_1.npz")
D={p:(W[p+"_conv6_w"]-W["base_conv6_w"]).reshape(128,-1) for p in ["A","B"]}
joint=np.concatenate(list(D.values()))
u,s,v=np.linalg.svd(joint,full_matrices=False)
direction=joint.mean(0); direction/=np.linalg.norm(direction)
print("joint spectrum",np.round(s[:16],3))
print("v1 mean-direction cosine",np.abs(v[0]@direction))
for p in ["A","B"]:
    c=D[p]@direction
    r=np.linalg.norm(D[p]-c[:,None]*direction,axis=1)
    c0=W[p+"_conv6_w"].reshape(128,-1)@direction
    g=d[p+"__pooled"].mean(0)
    print("\n",p,"sorted projection",np.round(np.sort(c),3))
    print("index delta projection; orthogonal residual norm; total projection; diagnostic mean")
    for i in range(128):
        print(f"{i:3d} {c[i]:7.3f} {r[i]:7.3f} {c0[i]:7.3f} {g[i]:7.3f}")
