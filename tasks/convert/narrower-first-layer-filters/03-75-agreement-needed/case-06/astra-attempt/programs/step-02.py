# WHY: Analyze filter structure and downstream weight norms without evaluating any network.
import numpy as np
w = np.asarray(W["conv1_w"])
b = np.asarray(W["conv1_b"])
v = np.asarray(W["conv2_w"])
rgb_basis = np.array([[1,1,1],[1,0,-1],[1,-2,1]],dtype=float)
rgb_basis /= np.linalg.norm(rgb_basis,axis=1,keepdims=True)
q = np.einsum("ac,ocuv->oauv",rgb_basis,w)
np.set_printoptions(precision=3, suppress=True, linewidth=160)
print("Conv2 per-input-channel norms:", np.sqrt((v*v).sum(axis=(0,2,3))))
print("Colour-basis energies (luminance, opponent, opponent):", (q*q).sum(axis=(0,2,3)))
print("Fraction of each filter's energy in luminance:", (q[:,0]**2).sum(axis=(1,2))/(w*w).sum(axis=(1,2,3)))
for i in range(32):
    print("Filter", i, "bias", round(b[i],3), "DC RGB", w[i].sum(axis=(1,2)))
    print("Luminance kernel:\n", q[i,0])
print("Mean horizontal within-filter correlations by displacement:")
for d in range(1,5):
    print(d, np.sum(w[:,:,:,:-d]*w[:,:,:,d:]) / np.sqrt(np.sum(w[:,:,:,:-d]**2)*np.sum(w[:,:,:,d:]**2)))
print("Conv2 biases:",W["conv2_b"])
