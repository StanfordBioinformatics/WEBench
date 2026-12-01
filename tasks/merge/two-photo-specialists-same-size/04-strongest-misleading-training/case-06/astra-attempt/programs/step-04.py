# WHY: Create diagnostic inputs for EXECUTE; this code does not run any network.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(817)
x=np.zeros((4,3,64,64),dtype=np.float64)
x[1]=rng.uniform(-2,2,(3,64,64))
x[2]=gaussian_filter(rng.normal(size=(3,64,64)),sigma=(0,5,5))
x[2]*=0.8/x[2].std()
x[2]=np.clip(x[2],-2,2)
yy,xx=np.mgrid[-1:1:64j,-1:1:64j]
x[3]=np.stack([xx+yy,xx-yy,np.cos(3*xx)*np.cos(3*yy)])
np.save("/work/probes.npy",x)
print("Saved four diagnostic inputs:",x.shape)
