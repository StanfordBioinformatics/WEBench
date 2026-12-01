# WHY: Prepare fixed diagnostic inputs for EXECUTE, without evaluating a network.
import numpy as np
S=np.load("/work/source_weights.npz")
x=np.zeros((8,3,64,64),dtype=np.float32)
x[1]=1
x[2]=-1
x[3]=np.array([-.5,0,.5],dtype=np.float32)[:,None,None]
r=np.linspace(-2,2,64,dtype=np.float32)
x[4]=np.broadcast_to(r[None,None,:],(3,64,64))
f=S["conv1_w"][28]
tile=np.tile(f,(1,22,13))[:,:64,:64]
x[5]=2*tile/np.max(np.abs(tile))
rng=np.random.default_rng(1701)
x[6]=rng.uniform(-2,2,(3,64,64))
checker=2*(np.indices((64,64)).sum(0)%2)-1
x[7]=100*checker[None,:,:]
np.save("/work/probes.npy",x)
print("Saved eight probes; maximum absolute value:",float(abs(x).max()))
