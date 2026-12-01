# WHY: Construct a fixed augmentation set without running the network or choosing transformations by results.
import numpy as np, json
X=np.load("/work/examples.npy")
blocks=[]; meta=[]
for flip in [False,True]:
    F=X[:,:,:,::-1] if flip else X
    P=np.pad(F,((0,0),(0,0),(4,4),(4,4)),mode="edge")
    for dy in [-4,0,4]:
        for dx in [-4,0,4]:
            if not flip and dy==0 and dx==0:
                continue
            blocks.append(P[:,:,4+dy:68+dy,4+dx:68+dx].copy())
            meta.extend([(int(flip),dy,dx,i) for i in range(36)])
Y=np.concatenate(blocks)
np.save("/work/augmented.npy",Y)
np.save("/work/augmented_meta.npy",np.array(meta,dtype=int))
batches=[]
for j,s in enumerate(range(0,len(Y),16)):
    path=f"/work/aug_{j:02d}.npy"
    np.save(path,Y[s:s+16])
    batches.append({"batch":j,"path":path,"start":s,"stop":min(s+16,len(Y))})
json.dump(batches,open("/work/aug_batches.json","w"))
print("Augmented samples:",len(Y),"batches:",len(batches))
