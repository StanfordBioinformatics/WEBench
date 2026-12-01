# WHY: Prepare fixed synthetic patterns for an allowed source-only scale check; no labels or fitting are used.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(51027)
ims=[]
for v in [-2.,-1.,0.,1.,2.]:
    ims.append(np.full((3,64,64),v))
for color in [[2,-2,-2],[-2,2,-2],[-2,-2,2],[1,.25,-.5]]:
    ims.append(np.broadcast_to(np.array(color)[:,None,None],(3,64,64)).copy())
yy,xx=np.mgrid[:64,:64]
for period in [4,16]:
    pat=np.sin(2*np.pi*xx/period)
    ims.append(np.broadcast_to(pat,(3,64,64)).copy())
for sigma in [0.,1.,3.,8.,16.]:
    im=rng.normal(size=(3,64,64))
    if sigma:
        im=np.stack([gaussian_filter(c,sigma,mode="reflect") for c in im])
    im=im/max(np.std(im),1e-12)*.7
    ims.append(np.clip(im,-2,2))
x=np.array(ims,dtype=np.float64)
np.save("/work/scale_patterns.npy",x)
print(x.shape, x.min(), x.max())
