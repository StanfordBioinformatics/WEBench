# WHY: Freeze the existing weight-only bt_scaled design and prepare disjoint validation batches; no fitting is performed.
import numpy as np, shutil
shutil.copyfile('/work/bt_scaled.npz','/work/answer.npz')
x=np.load('/work/validation.npy')
for k,start in enumerate(range(3,len(x),5)):
    np.save(f'/work/frozen_batch{k:02d}.npy',x[start:start+5])
print("Frozen /work/answer.npz; validation batches:",
      [(k,len(x[start:start+5])) for k,start in enumerate(range(3,len(x),5))])
d=np.load('/work/answer.npz')
print({k:(d[k].shape,str(d[k].dtype)) for k in d.files})
