# WHY: Measure weight-space colour/spatial structure and downstream weight norms, without evaluating activations.
import numpy as np
D = np.load("/work/source_weights.npz")
w = D["conv1_w"]
b = D["conv1_b"]
v = D["conv2_w"]
np.set_printoptions(precision=4, suppress=True, linewidth=160)

q = np.array([[1,1,1], [1,-1,0], [1,1,-2]], dtype=float)
q /= np.linalg.norm(q, axis=1, keepdims=True)
wc = np.einsum("ac,ocuv->oauv", q, w)
print("Colour-basis energy [luminance, R-G, R+G-2B]:", (wc*wc).sum(axis=(0,2,3)))
print("Per-channel conv2 norms:", np.sqrt((v*v).sum(axis=(0,2,3))))
print("Per-filter [luminance norm, chromatic norm, column-DC norm, row-DC norm]:")
print(np.column_stack([
    np.linalg.norm(wc[:,0].reshape(32,-1),axis=1),
    np.linalg.norm(wc[:,1:].reshape(32,-1),axis=1),
    np.linalg.norm(w.sum(axis=3).reshape(32,-1),axis=1)/np.sqrt(5),
    np.linalg.norm(w.sum(axis=2).reshape(32,-1),axis=1)/np.sqrt(3)
]))
print("Luminance kernels of largest norm filters:")
for o in np.argsort(np.linalg.norm(w.reshape(32,-1),axis=1))[-5:]:
    print("filter",o, "\n", wc[o])
print("Spatial Gram averaged across filters and colours:")
G = np.einsum("ocuv,ocij->uvij", w, w).reshape(15,15)
print("Eigenvalues:", np.linalg.eigvalsh(G))
print("Width Gram:\n",np.einsum("ocuv,ocuz->vz",w,w))
for name in ["conv2_b","conv3_b","conv4_b","conv5_b","conv6_b","attn_q","fc1_b","fc2_b"]:
    a=D[name]
    print(name, "range",a.min(),a.max(),"norm",np.linalg.norm(a))
