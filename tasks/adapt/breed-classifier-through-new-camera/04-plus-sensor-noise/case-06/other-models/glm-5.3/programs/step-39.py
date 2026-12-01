# WHY: Score pass 16 (images 16-23) for v1 and v4.
import numpy as np
gt = np.load('/work/gtE_idx.npy')
d = np.load('/work/pass_16.npz')
for k in ['v1','v4']:
    pr = np.argmax(d[f'{k}__outputs'],1)
    print(k, "agree:", (pr==gt[16:24]).sum(), "/8 | pred:", pr, "| gt:", gt[16:24])
