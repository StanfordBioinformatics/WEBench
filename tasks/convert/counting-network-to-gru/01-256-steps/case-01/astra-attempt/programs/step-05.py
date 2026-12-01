# WHY: Generate legal verification inputs for EXECUTE only; no network is run here.
import numpy as np
rng=np.random.default_rng(20260719)
for batch in range(2):
    x=np.empty((8,256,3),np.float64)
    x[:,:,:2]=2*rng.integers(0,2,size=(8,256,2))-1
    x[:,:,2]=(2*rng.integers(0,128,size=(8,256))-127)/128
    np.save(f"/work/public_law_{batch}.npy",x)
x=np.empty((8,256,3),np.float64)
for i in range(8):
    x[i,:,0]=1 if i%2 else -1
    x[i,:,1]=1 if (i//2)%2 else -1
    if i<4:
        x[i,:,2]=1 if i%2 else -1
    else:
        x[i,:,2]=np.where(np.arange(256)%2,127/128,-127/128)
np.save("/work/edge_cases.npy",x)
print("Saved two batches of 8 public-law sequences and 8 edge-case sequences, all length 256.")
