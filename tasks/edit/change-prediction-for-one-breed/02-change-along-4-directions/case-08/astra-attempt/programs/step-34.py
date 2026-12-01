# WHY: Prepare fixed robustness-test views, without changing or selecting weights.
import numpy as np
X=np.load("/work/examples.npy")
transforms=[(False,-4,-4),(False,4,4),(True,-4,4),(True,4,-4)]
Y=[]
for flip,dy,dx in transforms:
    T=X[:,:,:,::-1] if flip else X
    P=np.pad(T,((0,0),(0,0),(4,4),(4,4)),mode="edge")
    Y.append(P[:,:,4+dy:68+dy,4+dx:68+dx].copy())
Y=np.concatenate(Y)
for k,start in enumerate(range(0,len(Y),8)):
    np.save(f"/work/robustness_{k:02d}.npy",Y[start:start+8])
np.savez("/work/robustness_metadata.npz",
         ids=np.tile(np.arange(36),4),views=np.repeat(np.arange(4),36))
print("Prepared",len(Y),"test views in 18 paired-network batches.")
