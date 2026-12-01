# WHY: Inspect weight structure to guide an analytic 3-row-to-1-row conversion.
import numpy as np
print("Tensors:", list(W.keys()))
w = np.asarray(W["conv1_w"])
b = np.asarray(W["conv1_b"])
v = np.asarray(W["conv2_w"])
print("First-layer row norms:", np.linalg.norm(w, axis=(0,1,3)))
print("First-layer bias:", np.round(b, 4))
print("Columns: channel, row norms, collapsed/source norm, vertical-odd fraction, conv2 importance")
for o in range(32):
    rows = np.linalg.norm(w[o], axis=(0,2))
    total = np.linalg.norm(w[o])
    collapse = np.linalg.norm(w[o].sum(axis=1)) / total
    odd = np.linalg.norm((w[o,:,2,:]-w[o,:,0,:])/np.sqrt(2)) / total
    importance = np.linalg.norm(v[:,o])
    print(o, np.round(rows,3), round(collapse,3), round(odd,3), round(importance,3))
print("RGB-summed kernels, each output:")
for o in range(32):
    print(o, np.round(w[o].sum(axis=0),3).tolist())
np.savez("/work/source_weights.npz", **{k: np.asarray(W[k]) for k in W.keys()})
