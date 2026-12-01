# WHY: Construct diagnostic images for EXECUTE only; this does not evaluate any network.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(144)
images=np.zeros((8,3,64,64),dtype=np.float64)
images[1]=-1.0
images[2]=1.0
yy,xx=np.mgrid[-1:1:64j,-1:1:64j]
images[3]=np.stack([xx, yy, .5*(xx+yy)])
images[4]=rng.uniform(-2,2,(3,64,64))
for i in [5,6,7]:
    z=np.zeros((3,64,64))
    for sigma,amp in [(1,.4),(3,.6),(9,.8),(20,.7)]:
        t=gaussian_filter(rng.normal(size=(3,64,64)),(0,sigma,sigma))
        t=t/np.std(t,axis=(1,2),keepdims=True)
        z+=amp*t
    images[i]=np.clip(z/(2 if i==5 else 1),-2,2)
np.save("/work/probes.npy",images)
print("Saved",images.shape,"diagnostic images.")
