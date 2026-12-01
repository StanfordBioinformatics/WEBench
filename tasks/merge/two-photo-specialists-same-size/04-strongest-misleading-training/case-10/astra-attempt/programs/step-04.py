# WHY: Create diagnostic inputs only; network evaluation will be performed exclusively by EXECUTE.
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
rng=np.random.default_rng(12991)
x=np.zeros((8,3,64,64),dtype=np.float64)
x[1]=-1.
x[2]=1.
x[3]=rng.uniform(-2,2,(3,64,64))
for i,sigma in [(4,2),(5,5)]:
    z=gaussian_filter(rng.standard_normal((3,64,64)),(0,sigma,sigma))
    x[i]=np.clip(z/z.std(),-2,2)
yy,xx=np.mgrid[-1:1:64j,-1:1:64j]
x[6,0]=np.sin(8*xx)*np.cos(5*yy)
x[6,1]=2*np.exp(-4*(xx*xx+yy*yy))-1
x[6,2]=xx-yy
z=zoom(rng.uniform(-1.5,1.5,(3,8,8)),(1,8,8),order=1)
x[7]=z
np.save("/work/diagnostic_images.npy",x)
np.save("/work/diagnostic_first4.npy",x[:4])
np.save("/work/diagnostic_last4.npy",x[4:])
print("Saved eight bounded synthetic diagnostic images.")
