# WHY: Generate test inputs only; neither network is evaluated here.
import numpy as np
rng=np.random.default_rng(20260814)
x=np.empty((16,4096,3),dtype=np.float64)
x[:,:,:2]=2*rng.integers(0,2,size=(16,4096,2))-1
x[:,:,2]=(2*rng.integers(0,128,size=(16,4096))-127)/128
np.save("/work/random_a.npy",x[:8])
np.save("/work/random_b.npy",x[8:])
stress=np.empty((8,4096,3),dtype=np.float64)
t=np.arange(4096)
for i,(a,b) in enumerate([(-1,-1),(-1,1),(1,-1),(1,1)]):
    stress[i,:,0]=a
    stress[i,:,1]=b
    stress[i,:,2]=1 if i%2==0 else -1
for i in range(4,8):
    stress[i,:,0]=2*((t//(i-3))%2)-1
    stress[i,:,1]=2*((t//(i-2))%2)-1
    stress[i,:,2]=2*((t+i)%2)-1
np.save("/work/stress.npy",stress)
print("Saved three batches: 8 sequences x 4096 steps each.")
