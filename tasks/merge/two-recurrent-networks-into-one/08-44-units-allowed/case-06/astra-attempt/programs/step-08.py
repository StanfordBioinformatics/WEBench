# WHY: Prepare additional independent EXECUTE batches from the previously generated inputs;
# record that the submitted weights remain exactly the pre-test temporal design.
import numpy as np
from pathlib import Path
import hashlib
X=np.load('/work/inputs_all.npy')
for i in range(12):
    np.save(f'/work/validation_{i:02d}.npy',X[3+5*i:8+5*i])
assert Path('/work/answer.npz').read_bytes()==Path('/work/temporal.npz').read_bytes()
print('Unchanged answer SHA256:',hashlib.sha256(Path('/work/answer.npz').read_bytes()).hexdigest())
print('Prepared twelve batches of five sequences.')
