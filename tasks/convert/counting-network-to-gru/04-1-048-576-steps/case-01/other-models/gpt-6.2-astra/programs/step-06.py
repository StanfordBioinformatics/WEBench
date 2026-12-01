# WHY: Prepare independent legal sequences for an EXECUTE comparison of the already constructed network.
import numpy as np
rng=np.random.default_rng(3081)
x=np.empty((8,4096,3))
x[:,:,:2]=2*rng.integers(2,size=(8,4096,2))-1
x[:,:,2]=(2*rng.integers(128,size=(8,4096))-127)/128
np.save('/work/compare_inputs.npy',x)
