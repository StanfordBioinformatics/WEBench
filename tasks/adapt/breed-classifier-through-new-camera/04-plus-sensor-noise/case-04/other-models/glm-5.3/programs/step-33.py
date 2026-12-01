# WHY: Diagnose why cand_l0.50_m explodes: compare conv1_w/conv1_b magnitudes across all saved candidates (pure weight statistics, no network run).
import numpy as np, glob
for f in sorted(glob.glob('/work/cand_*.npz')):
    z = np.load(f)
    w = z['conv1_w']; b = z['conv1_b']
    print('%-28s |w|max %.3f |b|max %.3f  b[0:4] %s' % (f.split('/')[-1], np.abs(w).max(), np.abs(b).max(), np.round(b[:4],3)))
