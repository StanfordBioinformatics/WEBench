# WHY: Create fixed synthetic diagnostic inputs for EXECUTE; this code does not evaluate any network.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(707)
x=np.zeros((8,3,64,64),dtype=np.float64)
x[1]=1.0
x[2]=-1.0
x[3]=rng.uniform(-2,2,(3,64,64))
for j,sig in [(4,2),(5,6),(6,12)]:
    z=gaussian_filter(rng.normal(size=(3,64,64)),sigma=(0,sig,sig))
    x[j]=np.clip(z/(z.std()+1e-12)*0.7,-2,2)
y,z=np.mgrid[-1:1:64j,-1:1:64j]
x[7]=np.stack([1.5*y,1.5*z,1.5*y*z])
np.save('/work/diagnostic.npy',x)
print('Saved fixed diagnostic images:',x.shape)
