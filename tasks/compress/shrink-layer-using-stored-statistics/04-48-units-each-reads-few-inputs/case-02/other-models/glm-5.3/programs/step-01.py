# WHY: locate the preloaded weight arrays, save a private copy under /work, print basic facts
import numpy as np, os
print("work dir:", os.listdir('/work'))
arrs = None
if 'W' in globals():
    Wg = globals()['W']
    print('W type:', type(Wg))
    try:
        keys = list(Wg.keys())
        arrs = {k: np.asarray(Wg[k]) for k in keys}
    except Exception as e:
        print('keys() failed:', e)
        arrs = {k: np.asarray(getattr(Wg, k)) for k in dir(Wg)
                if not k.startswith('_') and hasattr(getattr(Wg, k), 'shape')}
else:
    print('no W in globals; globals:', sorted(k for k in globals() if not k.startswith('_')))
if arrs is None:
    # maybe arrays are global
    cand = {k: v for k, v in globals().items() if not k.startswith('_') and hasattr(v, 'shape')}
    print('global arrays:', {k: v.shape for k, v in cand.items()})
    arrs = cand
np.savez('/work/weights.npz', **arrs)
for k, v in sorted(arrs.items()):
    print(k, v.shape, v.dtype, 'maxabs %.4g' % float(np.abs(v).max()))
