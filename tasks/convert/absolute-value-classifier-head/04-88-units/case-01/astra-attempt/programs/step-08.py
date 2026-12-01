# WHY: Prepare fixed EXECUTE input batches by indexing calibration only; no network computations or weight changes occur.
import numpy as np
z=np.load('/work/source_arrays.npz');idx=np.load('/work/eval_indices.npy')
for batch in range(10):
    np.save(f'/work/compare3_{batch:02d}.npy',z['calibration'][idx[2+3*batch:5+3*batch]])
for batch in range(4,64):
    np.save(f'/work/eval_{batch:02d}.npy',z['calibration'][idx[batch*8:(batch+1)*8]])
print('Prepared 30 comparison vectors and later disjoint eight-vector batches.')
