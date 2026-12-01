# WHY: Inspect supplied tensors and weight statistics without evaluating any input.
import numpy as np, os
print(type(W))
print(list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k,a.shape,a.dtype,"range",float(a.min()),float(a.max()),"norm",float(np.linalg.norm(a)))
np.savez('/work/source_weights.npz',**{k:np.asarray(W[k]) for k in W})
print('files',os.listdir('/work'))
