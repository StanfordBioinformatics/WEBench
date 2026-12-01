# WHY: Score pass 22 (mixed eval images 8-15).
import numpy as np
gt = np.load('/work/gtM_idx.npy')
d = np.load('/work/pass_22.npz')
for k in ['final','final2']:
    pr = np.argmax(d[f'{k}__outputs'],1)
    print(k, "agree:", (pr==gt[8:16]).sum(), "/8 | pred:", pr, "| gt:", gt[8:16])
