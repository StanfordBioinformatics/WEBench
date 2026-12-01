# WHY: Create synthetic diagnostic inputs; no network is evaluated here.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(9009)
x=np.zeros((5,3,64,64),dtype=np.float64)
x[1]=rng.uniform(-2,2,(3,64,64))
for c in range(3):
    z=gaussian_filter(rng.normal(size=(64,64)),3)
    z=z/max(z.std(),1e-9)
    x[2,c]=np.clip(z*.65+rng.uniform(-.5,.5),-2,2)
    z=gaussian_filter(rng.normal(size=(64,64)),8)
    z=z/max(z.std(),1e-9)
    x[3,c]=np.clip(z*.6+rng.uniform(-.5,.5),-2,2)
yy,xx=np.mgrid[:64,:64]
x[4,0]=np.sin(xx/8)+.6*np.cos(yy/5)
x[4,1]=np.sin((xx+yy)/12)
x[4,2]=np.cos((xx-yy)/10)
np.save("/work/diagnostic_images.npy",x)
print("Saved",x.shape,"range",x.min(),x.max())
