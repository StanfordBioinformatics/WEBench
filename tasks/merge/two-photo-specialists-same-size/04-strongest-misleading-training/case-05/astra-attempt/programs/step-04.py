# WHY: Create fixed synthetic diagnostic inputs; this does not evaluate any network.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(904)
x=np.zeros((4,3,64,64),dtype=np.float64)
x[1]=rng.uniform(-2,2,(3,64,64))
smooth=gaussian_filter(rng.standard_normal((3,64,64)),sigma=(0,5,5),mode="reflect")
x[2]=np.clip(smooth/(smooth.std()+1e-12)*0.7,-2,2)
yy,xx=np.mgrid[-1:1:64j,-1:1:64j]
x[3,0]=1.2*xx
x[3,1]=1.2*yy
x[3,2]=0.8*np.cos(3*np.pi*xx)*np.cos(2*np.pi*yy)
np.save("/work/probes.npy",x)
print("Saved fixed zero, white-noise, smooth-noise, and gradient probes:",x.shape)
