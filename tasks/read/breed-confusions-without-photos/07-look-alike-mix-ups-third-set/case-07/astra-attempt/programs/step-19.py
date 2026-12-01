# WHY: Package additional, previously generated cat probes; no new images or adaptive image changes are made.
import numpy as np
groups=[list(range(10,14)),list(range(14,18)),list(range(18,22)),
        list(range(22,26)),list(range(26,30)),[30,31,40,41],
        list(range(42,46)),list(range(46,50))]
meta=[]
for b,ks in enumerate(groups):
    arr=[];m=[]
    for k in ks:
        a=np.load(f'/work/probes_{k//2:02d}.npy')
        for j in [2,5,6,7]:
            arr.append(a[(k%2)*8+j]);m.append([j,k])
    np.save(f'/work/cats_{b:02d}.npy',np.array(arr))
    meta.append(m)
np.save('/work/cat_extra_meta.npy',np.array(meta))
print('Packaged',len(groups)*16,'unchanged cat probes.')
