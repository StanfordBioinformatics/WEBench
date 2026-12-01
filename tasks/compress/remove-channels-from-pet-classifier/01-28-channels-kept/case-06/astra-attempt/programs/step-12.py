# WHY: Create bounded procedural inputs solely for a post-design EXECUTE sanity check.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(314159)
images=np.empty((8,3,64,64),np.float32)
yy,xx=np.mgrid[-1:1:64j,-1:1:64j]
images[0]=0
images[1]=np.stack([xx,yy,.5*(xx+yy)])
images[2]=np.stack([np.sin(4*xx),np.cos(5*yy),np.sin(3*(xx+yy))])
for i in range(3,8):
    shared=rng.standard_normal((64,64))
    shared=gaussian_filter(shared,1.0+0.7*(i-3))
    shared/=np.std(shared)
    colour=rng.standard_normal((3,64,64))
    colour=gaussian_filter(colour,(0,.6,.6))
    colour/=np.std(colour)
    images[i]=np.clip(.65*shared[None,:,:]+.25*colour+
                      rng.uniform(-.4,.4,(3,1,1)),-2,2)
np.save("/work/sanity_inputs.npy",images)
print("Saved",images.shape,"range",images.min(),images.max())
