# WHY: locate and load the read-only weight arrays, save them to /work/loaded.npz for later blocks, and print shapes/stats.
import numpy as np, os
print('files in /work:', os.listdir('/work'))
arrs = {}
Wd = None
try:
    Wd = W
except NameError:
    Wd = None
if Wd is not None:
    try:
        for k in list(Wd.keys()):
            arrs[str(k)] = np.asarray(Wd[k], dtype=np.float64)
    except Exception as e:
        print('dict-style failed:', e)
        try:
            for k in ["W1","b1","m1","v1","g1","be1","W2","b2","m2","v2","g2","be2","rank","gate"]:
                arrs[k] = np.asarray(getattr(Wd, k), dtype=np.float64)
        except Exception as e2:
            print('attr-style failed:', e2)
if not arrs:
    for f in sorted(os.listdir('/work')):
        p = os.path.join('/work', f)
        try:
            if f.endswith('.npz'):
                z = np.load(p)
                for k in z.files:
                    arrs[k] = np.asarray(z[k], dtype=np.float64)
            elif f.endswith('.npy'):
                arrs[f[:-4]] = np.asarray(np.load(p), dtype=np.float64)
        except Exception as e:
            print('load fail', f, e)
print('loaded keys:', sorted(arrs.keys()))
for k in sorted(arrs):
    a = arrs[k]
    print(k, a.shape, 'finite=', bool(np.isfinite(a).all()), 'absmax=%.6g' % float(np.abs(a).max()))
np.savez('/work/loaded.npz', **arrs)
