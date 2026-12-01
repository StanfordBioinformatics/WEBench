# WHY: Generate legal test inputs only; no network is evaluated here.
import numpy as np
rng=np.random.default_rng(710024)
x=np.empty((8,4096,3),dtype=np.float64)
x[:,:,:2]=2*rng.integers(0,2,size=(8,4096,2))-1
x[:,:,2]=(2*rng.integers(0,128,size=(8,4096))-127)/128
# Four fixed diagnostic patterns, selected from the source's symbolic structure.
x[4,:,:2]=1
x[4,0,:2]=-1
x[4,:,2]=np.where(np.arange(4096)%2,1.0,-1.0)
x[5,:,:2]=-1
x[5,:,2]=1.0
x[6,:,0]=1
x[6,:,1]=-1
x[6,:,2]=-1.0
x[7,:,:2]=1
x[7,:,2]=np.linspace(-1,1,4096)
np.save("/work/test_inputs.npy",x)
print("Saved 8 sequences, each 4096 steps.")
