import os, numpy as np
fs=[f for f in os.listdir('/work') if f!='test_inputs.npy']
print(fs)
for f in fs:
    p=os.path.join('/work',f)
    try:
        z=np.load(p,allow_pickle=True)
        print(f, list(z.keys()) if hasattr(z,'keys') else 'array')
        for k in (z.keys() if hasattr(z,'keys') else []):
            print(' ',k,z[k].shape)
    except Exception as e:
        print(f,'err',e)
