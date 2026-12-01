# WHY: Final validation: compute E_A, F_A, E_B, F_B for cand_J2 on the fresh 5-sequence set.
import numpy as np
d = np.load('/work/pass_9.npz')
yh = np.asarray(d['cand_J2__outputs'])
for src, sl in [('A', slice(0,4)), ('B', slice(4,8))]:
    y = np.asarray(d[f'{src}__outputs'])
    den = ((y - y.mean(axis=(0,1), keepdims=True))**2).sum()
    yq = y[:,192:256,:]; yhq = yh[:,192:256,sl]
    denq = ((yq - yq.mean(axis=(0,1),keepdims=True))**2).sum()
    print(f"{src}: E={np.sqrt(((yh[:,:,sl]-y)**2).sum()/den):.4f} "
          f"F={np.sqrt(((yhq-yq)**2).sum()/denq):.4f}")
# also per-channel errors
for src, sl in [('A', slice(0,4)), ('B', slice(4,8))]:
    y = np.asarray(d[f'{src}__outputs'])
    err = yh[:,:,sl]-y
    print(src, "per-channel rms:", np.round(np.sqrt((err**2).mean(axis=(0,1))),4))
