# WHY: Score pass 21 (mixed eval images 0-7) for final and final2.
import numpy as np
gt = np.argmax(np.concatenate([np.load(f'/work/pass_{p}.npz')['source__outputs'] for p in [18,19,20]],0),1)
np.save('/work/gtM_idx.npy', gt)
d = np.load('/work/pass_21.npz')
for k in ['final','final2']:
    pr = np.argmax(d[f'{k}__outputs'],1)
    print(k, "agree:", (pr==gt[:8]).sum(), "/8 | pred:", pr, "| gt:", gt[:8])
lg = np.concatenate([np.load(f'/work/pass_{p}.npz')['source__outputs'] for p in [18,19,20]],0)[:8]
for k in ['final','final2']:
    c = d[f'{k}__outputs']
    print(k, "corr %.3f rms %.3f" % (np.corrcoef(c.ravel(), lg.ravel())[0,1], np.sqrt(((c-lg)**2).mean())))
