# WHY: Create four diagnostic inputs; no network is evaluated here.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(417)
x=np.zeros((4,3,64,64),dtype=np.float32)
x[1]=rng.uniform(-2,2,(3,64,64))
smooth=gaussian_filter(rng.normal(size=(3,64,64)),sigma=(0,5,5))
smooth=smooth/np.max(np.abs(smooth))*1.8
x[2]=smooth
v=np.linspace(-1.7,1.7,64)
x[3,0]=v[None,:]
x[3,1]=v[:,None]
x[3,2]=0.8*np.cos(np.arange(64)[:,None]/5)*np.cos(np.arange(64)[None,:]/7)
np.save("/work/probes.npy",x)
print(x.shape,x.min(),x.max())
