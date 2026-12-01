# WHY: Generate legal diagnostic inputs without evaluating either network.
import numpy as np
rng=np.random.default_rng(60713969)
x=np.empty((8,4096,3),dtype=np.float64)
x[:,:,:2]=2*rng.integers(0,2,size=(8,4096,2))-1
x[:,:,2]=(2*rng.integers(0,128,size=(8,4096))-127)/128
np.save('/work/random_inputs.npy',x)
print("Saved",x.shape,"legal inputs to /work/random_inputs.npy")
