# WHY: Score pass 15 (images 8-15).
import numpy as np
gt = np.load('/work/gtE_idx.npy')
d = np.load('/work/pass_15.npz')
for k in ['v1','v2']:
    pr = np.argmax(d[f'{k}__outputs'],1)
    print(k, "agree:", (pr==gt[8:16]).sum(), "/8 | pred:", pr, "| gt:", gt[8:16])
lg = np.load('/work/gtE_logits.npy')[8:16]
for k in ['v1','v2']:
    c = d[f'{k}__outputs']
    print(k, "corr %.3f rms %.3f" % (np.corrcoef(c.ravel(), lg.ravel())[0,1], np.sqrt(((c-lg)**2).mean())))
