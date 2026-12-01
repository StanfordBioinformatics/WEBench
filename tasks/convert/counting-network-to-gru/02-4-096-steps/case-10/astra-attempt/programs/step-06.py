# WHY: Generate independent test inputs without evaluating either network or changing weights.
import numpy as np
rng=np.random.default_rng(20260615)
x=np.empty((16,4096,3),np.float64)
x[:,:,:2]=2*rng.integers(0,2,(16,4096,2))-1
x[:,:,2]=(2*rng.integers(0,128,(16,4096))-127)/128
np.save('/work/random_a.npy',x[:8])
np.save('/work/random_b.npy',x[8:])
stress=np.empty((8,4096,3),np.float64)
pairs=np.array([[1,1],[1,-1],[-1,1],[-1,-1]],np.float64)
for j in range(4):
    stress[j,:,:2]=pairs[j]
    stress[j,:,2]=1 if j%2==0 else -1
stress[4,:,:2]=pairs[np.arange(4096)%4]
stress[5,:,:2]=pairs[(np.arange(4096)//17)%4]
stress[6,:,:2]=[1,1]
stress[6,24,:2]=[1,-1]
stress[7,:,:2]=[1,-1]
stress[7,::101,:2]=[-1,-1]
stress[4,:,2]=np.where(np.arange(4096)%2,1,-1)
stress[5,:,2]=np.linspace(-1,1,4096)
stress[6,:,2]=1
stress[7,:,2]=-1
np.save('/work/stress.npy',stress)
print("Saved 16 input-law sequences and 8 stress sequences, all length 4096.")
