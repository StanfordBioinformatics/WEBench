# WHY: Prepare fixed endpoint inputs for EXECUTE, without evaluating any network.
import numpy as np
x=np.empty((8,4096,3),dtype=np.float64)
pairs=np.array([[-1,-1],[-1,1],[1,-1],[1,1]],dtype=np.float64)
t=np.arange(4096)
for k in range(4):
    x[k,:,:2]=pairs[k]
    x[k,:,2]=(-1.0 if k%2==0 else 1.0)
for k,period in enumerate([1,2,3,5]):
    x[k+4,:,:2]=pairs[(t+k)%4]
    x[k+4,:,2]=np.where((t//period)%2==0,-1.0,1.0)
np.save("/work/endpoint_inputs.npy",x)
print("Prepared",x.shape,"endpoint test inputs.")
