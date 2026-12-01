# WHY: Compare weight-derived cluster descriptors using signed products and
# positive parts of intermediate coefficient vectors. This does not compute
# activations for any input.
import numpy as np
z = np.load("/work/weight_clusters.npz")
lab = z["labels"]
M = {i: np.asarray(W[f"conv{i}_w"]).sum(axis=(2,3)) for i in (1,2,3,5,6)}
m4 = np.zeros((96,96))
for k in range(4):
    m4[24*k:24*(k+1),24*k:24*(k+1)] = W["conv4_w"][24*k:24*(k+1)].sum(axis=(2,3))
C = np.stack([(lab==i)/np.sum(lab==i) for i in range(10)])
d = C
for i in (6,5):
    d = np.maximum(d @ M[i],0)
d = np.maximum(d @ (np.eye(96)+m4),0)
d = np.maximum(d @ M[3],0)
d = np.maximum(d @ M[2],0)
rgb = d@M[1]
rgb0 = rgb-rgb.mean(axis=0)
signed = np.stack([z["rgb"][lab==i].mean(axis=0) for i in range(10)])
signed -= signed.mean(axis=0)
print("Cluster, signed centered RGB, positive-connection RGB, centered RGB")
for i in range(10):
    def unit(a):
        return np.round(a/(np.linalg.norm(a)+1e-15),3)
    print(i, unit(signed[i]), unit(rgb[i]), unit(rgb0[i]),
          "top conv1 connections", np.argsort(d[i])[-6:][::-1].tolist())
print("Positive connection descriptor correlation")
dn = d / np.linalg.norm(d,axis=1,keepdims=True)
print(np.round(dn@dn.T,2))
np.savez("/work/weight_colour_descriptors.npz", lower_directions=d, rgb=rgb,
         centered_signed_rgb=signed)
