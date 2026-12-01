# WHY: Generate permitted EXECUTE inputs without evaluating any network.
import numpy as np
rng=np.random.default_rng(927413)
T=256
random_inputs=np.empty((8,T,3),dtype=np.float64)
random_inputs[:,:,:2]=2*rng.integers(0,2,size=(8,T,2))-1
random_inputs[:,:,2]=(2*rng.integers(0,128,size=(8,T))-127)/128
np.save("/work/random_inputs.npy",random_inputs)
stress=np.empty((8,T,3),dtype=np.float64)
pairs=np.array([[1,1],[-1,-1],[1,-1],[-1,1]],dtype=np.float64)
for i in range(4):
    stress[i,:,:2]=pairs[i]
stress[4,:,:2]=pairs[np.arange(T)%4]
stress[5,:,:2]=pairs[(np.arange(T)//16)%4]
stress[6,:,:2]=pairs[np.arange(T)%2]
stress[7,:,:2]=2*rng.integers(0,2,size=(T,2))-1
stress[:,:,2]=(2*rng.integers(0,128,size=(8,T))-127)/128
stress[0,:,2]=1
stress[1,:,2]=-1
stress[2,:,2]=2*(np.arange(T)%2)-1
stress[3,:,2]=np.linspace(-1,1,T)
np.save("/work/stress_inputs.npy",stress)
print("Saved two input batches:",random_inputs.shape,stress.shape)
