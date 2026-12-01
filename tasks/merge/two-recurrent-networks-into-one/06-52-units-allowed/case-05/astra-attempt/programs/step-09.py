# WHY: Prepare additional independent EXECUTE batches and record the unchanged candidate's hash.
import numpy as np, hashlib
X=np.load('/work/validation_all.npy')[5:37]
for j in range(4):
    np.save(f'/work/vsrc{j}.npy',X[8*j:8*j+8])
for j in range(2):
    np.save(f'/work/vcand{j}.npy',X[16*j:16*j+16])
print('additional validation shape',X.shape)
print('answer sha256',hashlib.sha256(open('/work/answer.npz','rb').read()).hexdigest())
