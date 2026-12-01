# WHY: Prepare public-law input sequences for an EXECUTE verification pass.
import numpy as np
rng=np.random.default_rng(19471)
x=np.empty((8,4096,3),dtype=np.float64)
x[:,:,:2]=2*rng.integers(0,2,(8,4096,2))-1
x[:,:,2]=(2*rng.integers(0,128,(8,4096))-127)/128
np.save('/work/verify.npy',x)
