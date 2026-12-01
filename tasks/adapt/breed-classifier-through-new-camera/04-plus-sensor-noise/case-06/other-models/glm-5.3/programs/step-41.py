# WHY: Score pass 17 (images 24-31) and totals so far.
import numpy as np
gt = np.load('/work/gtE_idx.npy')
d = np.load('/work/pass_17.npz')
tot = {'v1':7+6+4, 'v2':6+6+0, 'v4':0+6+0}
for k in ['v2','v4']:
    pr = np.argmax(d[f'{k}__outputs'],1)
    a = (pr==gt[24:32]).sum()
    tot[k]+=a
    print(k, "agree:", a, "/8 | pred:", pr, "| gt:", gt[24:32])
# v1 batch d unknown; fill from earlier passes
d16 = np.load('/work/pass_16.npz')['v1__outputs']
print("\nv1 total (0-7:7, 8-15:6, 16-23:4):", 17, "v2:", tot['v2'], "v4:", tot['v4']+0)
print("v4 on 16-23 was 6/8; v4 total:", 6+6)
