# WHY: Generate eight legal verification sequences without evaluating either network.
import numpy as np
rng=np.random.default_rng(246810)
x=np.empty((8,4096,3))
x[:,:,:2]=2*rng.integers(0,2,size=(8,4096,2))-1
x[:,:,2]=(2*rng.integers(0,128,size=(8,4096))-127)/128
np.save('/work/verify_inputs.npy',x)
print(x.shape)
