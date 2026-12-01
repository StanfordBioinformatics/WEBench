# WHY: Create diagnostic inputs for EXECUTE, without evaluating any network.
import numpy as np
from scipy.ndimage import gaussian_filter
r=np.random.default_rng(402)
x=np.empty((4,3,64,64),dtype=np.float64)
x[0]=0
x[1]=r.uniform(-2,2,(3,64,64))
for i,sigma in [(2,2.0),(3,7.0)]:
    z=gaussian_filter(r.normal(size=(3,64,64)),sigma=(0,sigma,sigma),mode="reflect")
    z=z/(z.std()+1e-12)
    x[i]=np.clip(z,-2,2)
np.save("/work/diagnostic_images.npy",x)
print("Saved four diagnostic images:",x.shape)
