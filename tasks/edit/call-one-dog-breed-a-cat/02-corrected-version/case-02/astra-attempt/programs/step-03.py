# WHY: Form algebraic channel-path descriptors from weights to characterize the final-layer groups.
import numpy as np
W = np.load("/work/weights_copy.npz")
groups = np.load("/work/geometry.npz")["conv6_groups"]
A = W["fc1_w"]
d = W["fc2_w"][1] - W["fc2_w"][0]
# Spatially summed channel couplings; positive-path products are descriptors of weights only.
mats = [W[f"conv{i}_w"].sum(axis=(2,3)) for i in (2,3)]
R = np.eye(96)
for j in range(4):
    R[24*j:24*(j+1), 24*j:24*(j+1)] += W["conv4_w"][24*j:24*(j+1)].sum(axis=(2,3))
mats += [R, W["conv5_w"].sum(axis=(2,3)), W["conv6_w"].sum(axis=(2,3))]
P = np.eye(32)
for M in mats:
    N = np.maximum(M,0)
    N /= np.maximum(N.sum(axis=1,keepdims=True),1e-12)
    P = N @ P
# DC and fine-scale energy of first-layer filters.
F = W["conv1_w"]
dc = F.sum(axis=(2,3))
energy = np.linalg.norm(F,axis=(1,2,3)) if False else np.sqrt((F*F).sum(axis=(1,2,3)))
fine = np.sqrt((np.diff(F,axis=2)**2).sum(axis=(1,2,3))+(np.diff(F,axis=3)**2).sum(axis=(1,2,3))) / energy
print("first-layer descriptors [index, RGB DC, fine/energy]:")
for i in range(32):
    print(i, np.round(dc[i],2), round(float(fine[i]),2))
print("group descriptors:")
for j in np.unique(groups):
    ii = np.flatnonzero(groups==j)
    coupling = A[:,ii].mean(axis=1)
    desc = P[ii].mean(axis=0)
    print(j, "channels", ii.tolist(), "bias",round(float(W["conv6_b"][ii].mean()),2),
          "q",round(float(W["attn_q"][ii].mean()),2),
          "signed-positive-head",round(float(d @ np.maximum(coupling,0)),3),
          "RGB-path",np.round(desc@dc,3), "fine",round(float(desc@fine),3))
    print(" dog row links",[(int(t),round(float(coupling[t]),3)) for t in np.argsort(np.where(d>0.2,coupling,-100))[-5:][::-1]])
    print(" cat row links",[(int(t),round(float(coupling[t]),3)) for t in np.argsort(np.where(d<-.2,coupling,-100))[-5:][::-1]])
np.savez("/work/path_descriptors.npz", path=P, dc=dc, fine=fine)
