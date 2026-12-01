# WHY: Measure colour modes and spatial weight statistics; these are tensor-only calculations.
import numpy as np
d = np.load("/work/source_weights.npz")
w = d["conv1_w"]
b = d["conv1_b"]
dc = w.sum(axis=(2,3))
rgb_gram = np.einsum("ocuv,oduv->cd", w, w)
print("RGB weight Gram:\n", np.round(rgb_gram, 5))
ev, U = np.linalg.eigh(rgb_gram)
print("Eigenvalues:", ev)
print("Eigenvectors (columns):\n", U)

luma = np.ones(3)/np.sqrt(3)
redblue = np.array([1.,0.,-1.])/np.sqrt(2)
green = np.array([1.,-2.,1.])/np.sqrt(6)
basis = np.stack([luma, redblue, green], axis=1)
wc = np.einsum("ocuv,cm->omuv", w, basis)
print("Mode energies [equal-RGB, R-B, R-2G+B]:",
      np.sum(wc**2, axis=(0,2,3)))
print("Per-filter [mode norms, RGB DC components]:")
for i in range(32):
    print(i, np.round(np.linalg.norm(wc[i], axis=(1,2)), 4), np.round(dc[i],4))
print("Spatial Gram normalized by diagonal, averaged over RGB and filters:")
sp = w.reshape(96,15)
gram = sp.T @ sp
print(np.round(gram / np.sqrt(np.outer(np.diag(gram),np.diag(gram))), 3))
print("Per-input-channel conv2 norms:",
      np.round(np.sqrt(np.sum(d["conv2_w"]**2,axis=(0,2,3))),4))
