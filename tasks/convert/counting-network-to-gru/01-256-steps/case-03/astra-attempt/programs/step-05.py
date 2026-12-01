# WHY: Generate independent test inputs for EXECUTE; this does not evaluate a network.
import numpy as np
rng=np.random.default_rng(20260914)
x=np.empty((8,256,3),dtype=np.float64)
x[:,:,:2]=rng.choice([-1.,1.],size=(8,256,2))
x[:,:,2]=(2*rng.integers(0,128,size=(8,256))-127)/128
# Four constant-sign stress cases, with changing analogue values.
for j,pair in enumerate([(1.,1.),(1.,-1.),(-1.,1.),(-1.,-1.)],start=4):
    x[j,:,:2]=pair
np.save("/work/test_inputs.npy",x)
print("Saved",x.shape,"inputs: four public-law draws and four constant-sign stress cases.")
