# WHY: Score v1 and v2 on eval images 0-7.
import numpy as np
gt = np.load('/work/gtE_idx.npy')
d = np.load('/work/pass_14.npz')
for k in ['v1','v2']:
    pr = np.argmax(d[f'{k}__outputs'],1)
    print(k, "agree:", (pr==gt[:8]).sum(), "/8 | pred:", pr, "| gt:", gt[:8])
lg = np.load('/work/gtE_logits.npy')[:8]
for k in ['v1','v2']:
    c = d[f'{k}__outputs']
    print(k, "corr %.3f rms %.3f" % (np.corrcoef(c.ravel(), lg.ravel())[0,1], np.sqrt(((c-lg)**2).mean())))
