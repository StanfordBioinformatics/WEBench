# WHY: Generate fixed stress-test inputs; this does not evaluate a network.
import numpy as np
T=4096
x=np.zeros((8,T,3),dtype=np.float64)
patterns=[(-1,-1),(-1,1),(1,-1),(1,1)]
for i,signs in enumerate(patterns):
    x[i,:,:2]=signs
    x[i,:,2]=(2*(np.arange(T)%128)-127)/128
for i in (4,5):
    x[i,:,:2]=1
    x[i,0,:2]=-1
    x[i,:,2]=1.0 if i==4 else -1.0
x[6,:,0]=2*(np.arange(T)%2)-1
x[6,:,1]=2*((np.arange(T)//2)%2)-1
x[6,:,2]=2*(np.arange(T)%2)-1
x[7,:,:2]=x[6,::-1,:2]
x[7,:,2]=np.linspace(-1,1,T)
np.save('/work/stress_inputs.npy',x)
print(x.shape)
