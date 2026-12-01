# WHY: Prepare additional validation batches without changing or fitting the candidate.
import numpy as np
X=np.load('/work/validation_inputs.npy')
for b in range(3):
    start=5+16*b
    np.save(f'/work/validation_batch_{b}.npy',X[start:start+16])
A=np.load('/work/answer.npz'); B=np.load('/work/linear_merge.npz')
assert set(A.files)==set(B.files)
assert all(np.array_equal(A[k],B[k]) for k in A.files)
print('Submission equals the tested construction exactly.')
print('Prepared batches: sequence indices 5:21, 21:37, 37:53.')
