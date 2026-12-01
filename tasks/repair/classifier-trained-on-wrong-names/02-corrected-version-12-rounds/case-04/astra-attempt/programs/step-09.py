# WHY: Generate fixed non-photographic inputs solely for an EXECUTE numerical sanity check.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(202608)
images=[]
images.append(np.zeros((3,64,64),dtype=np.float64))
images.append(np.full((3,64,64),-1.0,dtype=np.float64))
images.append(np.full((3,64,64),1.0,dtype=np.float64))
yy,xx=np.mgrid[:64,:64]
ramp=(xx+yy)/63.0-1.0
images.append(np.stack([ramp,0.5*ramp,-ramp]))
for scale in [0.7,2.0,5.0,10.0]:
    image=gaussian_filter(rng.standard_normal((3,64,64)),sigma=(0,scale,scale))
    image=image/(image.std()+1e-12)
    images.append(np.clip(0.65*image,-2,2))
inputs=np.stack(images).reshape(8,-1)
np.save("/work/sanity_inputs.npy",inputs)
print("Input shape",inputs.shape,"range",inputs.min(),inputs.max())
print("These inputs contain no supplied or external photographs.")
