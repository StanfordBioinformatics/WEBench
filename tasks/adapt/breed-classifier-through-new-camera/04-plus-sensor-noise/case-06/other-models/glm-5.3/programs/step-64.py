# WHY: Score pass 25 (mixed eval images 32-39) — note the ground truth for these images is in pass 20.
import numpy as np
# mixed eval ground truth: images 32-47 correspond to pass_20 (xpM_2 = images 32..47)
gt = np.argmax(np.load('/work/pass_20.npz')['source__outputs'],1)[8:16]
d = np.load('/work/pass_25.npz')
for k in ['cand_eq0','final']:
    pr = np.argmax(d[f'{k}__outputs'],1)
    print(k, "agree:", (pr==gt).sum(), "/8 | pred:", pr, "| gt:", gt)
