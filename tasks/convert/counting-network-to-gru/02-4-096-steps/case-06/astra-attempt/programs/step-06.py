# WHY: Generate test inputs only; no network is evaluated here.
import numpy as np
rng=np.random.default_rng(531048)
for batch in range(2):
    x=np.empty((8,4096,3),dtype=np.float64)
    x[:,:,:2]=rng.choice(np.array([-1.,1.]),size=(8,4096,2))
    x[:,:,2]=(2*rng.integers(0,128,size=(8,4096))-127)/128
    np.save(f"/work/random_{batch}.npy",x)

x=np.empty((8,4096,3),dtype=np.float64)
t=np.arange(4096)
pairs=np.array([[-1.,-1.],[-1.,1.],[1.,-1.],[1.,1.]])
for i in range(4):
    x[i,:,:2]=pairs[i]
    x[i,:,2]=np.where((t//(i+1))%2,1.,-1.)
x[4,:,:2]=pairs[t%4]
x[5,:,:2]=pairs[(t//85)%4]
x[6,:,0]=np.where(t%2,1.,-1.)
x[6,:,1]=np.where((t//3)%2,1.,-1.)
x[7,:,:2]=rng.choice(np.array([-1.,1.]),size=(4096,2))
for i in range(4,8):
    x[i,:,2]=2*((t*(2*i+1))%129)/128-1
x[6,0,2]=1.
x[7,0,2]=-1.
np.save("/work/structured.npy",x)
print("Prepared 24 sequences, each 4096 steps.")
