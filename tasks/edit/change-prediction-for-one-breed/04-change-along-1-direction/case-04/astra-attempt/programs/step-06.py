# WHY: Prepare a fixed, symmetric set of augmentation inputs for EXECUTE.
import numpy as np, json
X=np.load("/work/images.npy")
specs=[(True,0,0),(False,-4,-4),(False,4,4),(True,-4,4),(True,4,-4)]
views=[]; ids=[]
for flip,dy,dx in specs:
    for i,x in enumerate(X):
        y=x[:,:,::-1] if flip else x
        p=np.pad(y,((0,0),(4,4),(4,4)),mode="edge")
        views.append(p[:,4+dy:68+dy,4+dx:68+dx])
        ids.append(i)
Y=np.stack(views)
np.save("/work/augmented.npy",Y)
np.save("/work/augmented_ids.npy",np.array(ids))
for k,start in enumerate(range(0,len(Y),16)):
    np.save(f"/work/aug_{k:02d}.npy",Y[start:start+16])
print("Prepared",len(Y),"inputs in",int(np.ceil(len(Y)/16)),"batches.")
