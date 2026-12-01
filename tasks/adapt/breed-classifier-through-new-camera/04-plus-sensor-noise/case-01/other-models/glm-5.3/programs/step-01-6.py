# WHY: Look for any files created by EXECUTE (results are said to be saved under /work) and list all files with sizes.
import os, numpy as np
for f in sorted(os.listdir('/work')):
    p = '/work/'+f
    print(f, os.path.getsize(p))
    if f.endswith('.npy'):
        try:
            a = np.load(p)
            print('  ', a.shape, a.dtype)
        except Exception as e:
            print('  err', e)
