# WHY: Split the already constructed probe bank into EXECUTE-sized batches and inspect result-file keys.
import numpy as np
for kind in ['portraits','textures']:
    A=np.load('/work/'+kind+'.npy')
    for b in range(16):
        np.save(f'/work/{kind}_{b:02d}.npy',A[b*16:(b+1)*16])
P=np.load('/work/pass_1.npz')
print([(k,P[k].shape) for k in P.files])
