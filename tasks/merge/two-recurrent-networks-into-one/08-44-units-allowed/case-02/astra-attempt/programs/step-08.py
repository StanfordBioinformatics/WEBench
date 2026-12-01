# WHY: Prepare independent validation batches; verify the submitted candidate remains unchanged.
import numpy as np
from pathlib import Path
X=np.load('/work/validation_inputs.npy')
for i in range(4):
    np.save('/work/holdout_%d.npy'%i,X[32+16*i:48+16*i])
assert Path('/work/answer.npz').read_bytes()==Path('/work/merge_law.npz').read_bytes()
print('Prepared four batches of 16 unused sequences. answer.npz is unchanged.')
