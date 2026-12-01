# WHY: Concatenate two input batches (16 sequences) so the candidate can be run on them in a single pass; also copy cand1 to the answer file.
import numpy as np, shutil
X = np.concatenate([np.load('/work/in_1.npy'), np.load('/work/in_2.npy')], axis=0)
np.save('/work/in_1_2.npy', X); print(X.shape)
shutil.copy('/work/cand1.npz', '/work/answer.npz')
d = np.load('/work/answer.npz'); print({k: d[k].shape for k in d.files}, {k: str(d[k].dtype) for k in d.files})
