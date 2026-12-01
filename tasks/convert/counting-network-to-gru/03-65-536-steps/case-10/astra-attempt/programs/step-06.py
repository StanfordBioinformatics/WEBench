# WHY: Generate admissible diagnostic inputs for EXECUTE; this does not run a network.
import numpy as np
rng=np.random.default_rng(901729)
x=np.empty((8,4096,3),dtype=np.float64)
x[:,:,:2]=rng.choice([-1.,1.],size=(8,4096,2))
x[:,:,2]=(2*rng.integers(0,128,size=(8,4096))-127)/128
x[4,:,:2]=1.
x[5,:,:2]=-1.
x[5,:,2]=np.where(np.arange(4096)%2,1.,-1.)
pattern=np.array([[1.,1.],[1.,-1.],[-1.,1.],[-1.,-1.]])
x[6,:,:2]=pattern[np.arange(4096)%4]
x[6,:,2]=np.linspace(-1.,1.,4096)
x[7,:,2]=rng.choice([-1.,0.,1.],size=4096)
np.save("/work/diagnostic_inputs.npy",x)
print("Saved",x.shape,"to /work/diagnostic_inputs.npy")
