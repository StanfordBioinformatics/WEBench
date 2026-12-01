# WHY: Prepare three additional public-law test batches; the candidate remains unchanged.
import numpy as np
X=np.load('/work/inputs64.npy')
for start in [5,10,15]:
    np.save(f'/work/inputs_{start}_{start+5}.npy',X[start:start+5])
a=np.load('/work/answer.npz'); b=np.load('/work/shared16.npz')
print('Answer unchanged:',all(np.array_equal(a[k],b[k]) for k in a.files))
