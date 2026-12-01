# WHY: Inspect supplied weights and first-layer spatial structure; no network is run.
import numpy as np
print("Arrays:", [(k, np.asarray(v).shape) for k,v in W.items()])
w = np.asarray(W["conv1_w"], dtype=np.float64)
b = np.asarray(W["conv1_b"], dtype=np.float64)
np.set_printoptions(precision=4, suppress=True, linewidth=160)
print("bias:", b)
print("per-filter norm:", np.linalg.norm(w.reshape(32,-1),axis=1))
print("energy by column:", np.sum(w*w,axis=(0,1,2)))
print("energy by row:", np.sum(w*w,axis=(0,1,3)))
print("DC sums per colour:\n", w.sum(axis=(2,3)))
print("Colour-summed spatial filters:")
for i in range(32):
    print(i, "bias", b[i], "\n", w[i].sum(axis=0))
np.savez("/work/source_weights.npz", **{k:np.asarray(v) for k,v in W.items()})
