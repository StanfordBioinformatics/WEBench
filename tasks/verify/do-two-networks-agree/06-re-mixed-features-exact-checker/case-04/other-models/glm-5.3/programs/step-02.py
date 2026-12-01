# WHY: locate the supplied weight file(s) under /work and list tensor names/shapes before doing the algebra.
import os, glob, numpy as np
for p in sorted(glob.glob('/work/**/*', recursive=True)):
    print(p)
for p in glob.glob('/work/*.npz'):
    try:
        z=np.load(p)
        print('NPZ',p,z.files)
        for k in z.files: print(k,z[k].shape,z[k].dtype)
    except Exception as e: print(p,e)
