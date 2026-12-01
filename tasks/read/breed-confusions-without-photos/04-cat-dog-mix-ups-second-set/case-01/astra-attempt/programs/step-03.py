# WHY: Compare label directions through weight products; no inputs or network activations are computed.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=160)
V = np.asarray(W["fc2_w"])
V = V - V.mean(axis=0, keepdims=True)
A = np.asarray(W["fc1_w"])
def show(name, z):
    z = z.reshape(8,-1)
    norms = np.linalg.norm(z, axis=1)
    print(name, "norms", norms)
    print(z@z.T / np.outer(norms,norms))
show("fc2 @ fc1", V@A)
show("fc2 @ positive(fc1)", V@np.maximum(A,0))
z = V@A
saved={"head":z}
for l in [6,5,4,3,2,1]:
    k = np.asarray(W[f"conv{l}_w"])
    if l == 4:
        t = np.zeros((96,96))
        for g in range(4):
            t[g*24:(g+1)*24,g*24:(g+1)*24] = k[g*24:(g+1)*24].sum(axis=(2,3))
        t += np.eye(96)
    else:
        t = k.sum(axis=(2,3))
    z = z@t
    saved[f"through{l}"] = z
    show(f"Signed kernel-sum product through conv{l}",z)
print("Input-channel signed path coefficients:")
print(z)
np.savez("/work/path_geometry.npz", **saved)
