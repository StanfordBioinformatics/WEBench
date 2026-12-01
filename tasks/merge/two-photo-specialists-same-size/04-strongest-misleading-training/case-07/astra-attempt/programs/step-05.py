# WHY: Create fixed diagnostic images without evaluating any network.
import numpy as np
from scipy.ndimage import gaussian_filter
r=np.random.default_rng(6406)
x=np.zeros((4,3,64,64),dtype=np.float64)
x[1]=r.uniform(-2,2,(3,64,64))
x[2]=gaussian_filter(r.normal(size=(3,64,64)),sigma=(0,5,5))
x[2]=np.clip(x[2]/x[2].std()*0.7,-2,2)
yy,xx=np.mgrid[-1:1:64j,-1:1:64j]
x[3,0]=1.2*np.sin(8*xx)*np.cos(5*yy)
x[3,1]=np.where(xx*xx+yy*yy<.4,1.0,-.7)
x[3,2]=.7*xx-.5*yy
np.save("/work/probes.npy",x)
print("Saved four fixed synthetic probes", x.shape)
