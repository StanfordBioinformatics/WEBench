# WHY: analyze EXECUTE pass 1 results (source logits / fc1 / pooled on synthetic probes): scale, sparsity, prediction diversity
import numpy as np
np.set_printoptions(precision=2, suppress=True, linewidth=220)
d = np.load('/work/pass_1.npz')
print(d.files)
z = d['source__outputs']; h = d['source__fc1']; g = d['source__pooled']
print('logits shape', z.shape)
zc = z - z.mean(1, keepdims=True)
print('argmax classes:', z.argmax(1))
print('centered logits per probe (rows):'); print(zc)
print('logit row mean (common mode):', z.mean(1))
print('per-probe std across classes:', zc.std(1))
print('top1-top2 gaps:', np.sort(z,1)[:,-1]-np.sort(z,1)[:,-2])
print('h: mean %.3f, frac active %.3f, per-probe L2 norm:' % (h.mean(), (h>0).mean()), np.linalg.norm(h,axis=1))
print('h per-probe frac active:', (h>0).mean(1))
print('h per-unit frac active (sorted):', np.sort((h>0).mean(0)))
print('h max', h.max(), ' g: mean %.3f frac>0 %.3f max %.3f' % (g.mean(), (g>0).mean(), g.max()), ' g norms', np.linalg.norm(g,axis=1))
