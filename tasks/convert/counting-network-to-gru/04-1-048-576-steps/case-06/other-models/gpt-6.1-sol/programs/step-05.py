# WHY: Prepare legal diagnostic inputs without evaluating either network.
import numpy as np
rng=np.random.default_rng(715902)
x=np.empty((8,4096,3),dtype=np.float64)
x[:,:,:2]=rng.choice(np.array([-1.,1.]),size=(8,4096,2))
x[:,:,2]=(2*rng.integers(0,128,size=(8,4096))-127)/128
for j,pair in enumerate([(-1.,-1.),(-1.,1.),(1.,-1.),(1.,1.)],start=4):
    x[j,:,:2]=pair
    x[j,:,2]=np.where(np.arange(4096)%2==0,-127/128,127/128)
np.save('/work/diagnostic_inputs.npy',x)
print('Saved',x.shape)
