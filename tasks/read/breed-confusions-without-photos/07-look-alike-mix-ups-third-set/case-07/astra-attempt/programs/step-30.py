# WHY: Package untouched full-body cat probes to broaden framing coverage.
import numpy as np
meta=[]
for b in range(4):
    arr=[];m=[]
    for k in range(66+4*b,70+4*b):
        a=np.load(f'/work/probes_{k//2:02d}.npy')
        for j in [2,5,6,7]:
            arr.append(a[(k%2)*8+j]);m.append([j,k])
    np.save(f'/work/cat_full_{b:02d}.npy',np.array(arr))
    meta.append(m)
np.save('/work/cat_full_meta.npy',np.array(meta))
print('Packaged 64 unchanged full-body probes.')
