# WHY: Create four diagnostic images; this does not run or fit a network.
import numpy as np
rng=np.random.default_rng(824)
imgs=np.empty((4,3,64,64),dtype=np.float64)
imgs[0]=0
imgs[1]=rng.uniform(-2,2,(3,64,64))
y,x=np.mgrid[:64,:64]
imgs[2]=np.stack([2*np.sin(x/12),2*np.cos(y/15),1.5*np.sin((x+y)/20)])
imgs[3]=np.repeat(np.repeat(rng.uniform(-2,2,(3,8,8)),8,1),8,2)
np.save("/work/diagnostic.npy",imgs)
