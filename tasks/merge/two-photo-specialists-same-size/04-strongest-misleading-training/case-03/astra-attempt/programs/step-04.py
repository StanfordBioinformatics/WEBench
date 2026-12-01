# WHY: Prepare diagnostic inputs for the permitted EXECUTE interface; no network is run here.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(202607)
x=np.zeros((4,3,64,64),dtype=np.float64)
x[1]=rng.uniform(-2,2,size=(3,64,64))
for c in range(3):
    z=gaussian_filter(rng.normal(size=(64,64)),sigma=5)
    x[2,c]=1.5*z/max(abs(z.min()),abs(z.max()))
y,t=np.mgrid[-1:1:64j,-1:1:64j]
x[3,0]=1.5*t
x[3,1]=1.5*y
x[3,2]=2*np.exp(-5*(t*t+y*y))-1
np.save("/work/probes.npy",x)
print("Saved four bounded synthetic diagnostic images.")
