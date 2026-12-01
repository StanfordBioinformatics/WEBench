# WHY: Score pass 23 (mixed eval images 16-23) and running totals.
import numpy as np
gt = np.load('/work/gtM_idx.npy')
d = np.load('/work/pass_23.npz')
tot = {'final': 8+6, 'final2': 7+8}
for k in ['final','final2']:
    pr = np.argmax(d[f'{k}__outputs'],1)
    a = (pr==gt[16:24]).sum()
    tot[k]+=a
    print(k, "agree:", a, "/8 | pred:", pr, "| gt:", gt[16:24])
print("totals so far (24 images):", tot)
