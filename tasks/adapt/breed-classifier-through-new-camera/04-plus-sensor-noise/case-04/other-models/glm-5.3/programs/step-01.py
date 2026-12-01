# WHY: Locate the provided weight/camera arrays on disk and inventory them before designing the inverse-camera transform.
import os, glob, numpy as np
for f in sorted(os.listdir('/work')):
    print(f, os.path.getsize('/work/'+f))
for f in sorted(glob.glob('/work/*')):
    if f.endswith('.npz'):
        try:
            d = np.load(f)
            print('==', f, sorted(d.files))
        except Exception as ex:
            print('==', f, 'err', ex)
