# WHY: Cluster late-layer weight directions and compose channel-summed weight
# matrices to inspect their colour structure. No inputs or network outputs are used.
import numpy as np
from scipy.cluster.vq import kmeans2
w6 = np.asarray(W["conv6_w"]).reshape(128,-1)
u, sv, vt = np.linalg.svd(w6, full_matrices=False)
z = u[:,:10]
z /= np.linalg.norm(z,axis=1,keepdims=True)
best = None
for seed in range(40):
    centers, lab = kmeans2(z, 10, iter=80, minit="++", seed=seed)
    loss = np.sum((z-centers[lab])**2)
    if best is None or loss < best[0]:
        best = (loss, centers, lab)
loss, centers, lab = best
M = {i: np.asarray(W[f"conv{i}_w"]).sum(axis=(2,3)) for i in (1,2,3,5,6)}
m4 = np.zeros((96,96))
for k in range(4):
    m4[k*24:(k+1)*24,k*24:(k+1)*24] = np.asarray(W["conv4_w"])[k*24:(k+1)*24].sum(axis=(2,3))
chain = M[6]@M[5]@(np.eye(96)+m4)@M[3]@M[2]
rgb = chain@M[1]
q = np.asarray(W["attn_q"])
b = np.asarray(W["conv6_b"])
print("Clustering weight-only loss",loss)
print("Singular values", np.round(sv[:20],3))
print("Cluster: size, mean bias, mean attention, algebraic RGB direction, members")
for k in range(10):
    ids = np.flatnonzero(lab==k)
    r = rgb[ids].mean(axis=0)
    r /= max(np.linalg.norm(r),1e-12)
    print(k, len(ids), round(float(b[ids].mean()),3),
          round(float(q[ids].mean()),3), np.round(r,3), ids.tolist())
print("Cluster center cosine matrix:")
cn = centers/np.linalg.norm(centers,axis=1,keepdims=True)
print(np.round(cn@cn.T,2))
np.savez("/work/weight_clusters.npz", labels=lab, centers=centers, singular_values=sv,
         rgb=rgb, first_layer_chain=chain)
