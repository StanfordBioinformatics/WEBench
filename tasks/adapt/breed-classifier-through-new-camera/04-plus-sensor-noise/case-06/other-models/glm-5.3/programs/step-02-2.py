# WHY: Save the three candidate networks also as combined files and verify shapes; nothing else.
import numpy as np
for f in ['c1','c2','c3']:
    d = np.load(f'/work/{f}.npz')
    print(f, {k: d[k].shape for k in sorted(d)}, d['conv1_w'].dtype)
