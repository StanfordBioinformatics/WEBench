# WHY: Inspect head norms, biases, and the relabelling matrix using weights only.
import numpy as np, os
print(type(W))
print(list(W.keys()))
for name in ['fc1_w','fc1_b','fc2_w','fc2_b','mislabel_matrix']:
    a=np.asarray(W[name])
    print(name, a.shape, 'min/max',a.min(),a.max(),'norm',np.linalg.norm(a))
    if a.size<=144:
        print(a)
np.savez('/work/source_weights.npz', **{k:np.asarray(v) for k,v in W.items()})
print('work files', os.listdir('/work'))
