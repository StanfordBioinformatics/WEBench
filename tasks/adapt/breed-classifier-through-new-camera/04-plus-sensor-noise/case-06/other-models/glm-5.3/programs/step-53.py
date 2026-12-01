# WHY: Score pass 24 (mixed eval images 24-31) and final totals over 32 images.
import numpy as np
gt = np.load('/work/gtM_idx.npy')
d = np.load('/work/pass_24.npz')
tot = {'final': 8+6+7, 'final2': 7+8+6}
for k in ['final','final2']:
    pr = np.argmax(d[f'{k}__outputs'],1)
    a = (pr==gt[24:32]).sum()
    tot[k]+=a
    print(k, "agree:", a, "/8 | pred:", pr, "| gt:", gt[24:32])
print("totals over 32 mixed images:", tot)
# check where disagreements occur
print("margins on those images:")
lg = np.concatenate([np.load(f'/work/pass_{p}.npz')['source__outputs'] for p in [18,19,20]],0)
srt = np.sort(lg,1); marg = srt[:,-1]-srt[:,-2]
print(np.round(marg,2))
