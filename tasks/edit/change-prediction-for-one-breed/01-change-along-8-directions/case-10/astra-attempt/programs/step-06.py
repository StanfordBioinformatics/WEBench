# WHY: Prepare fixed flip/translation augmentations for EXECUTE, not for optimization.
import numpy as np
X=np.concatenate([np.load("/work/target_images.npy"),
                  np.load("/work/close_images.npy"),
                  np.load("/work/unrelated_images.npy")])
transforms=[(flip,dy,dx) for flip in (False,True)
            for dy,dx in [(0,0),(-4,0),(4,0),(0,-4),(0,4)]]
xs=[]; meta=[]
for i,x in enumerate(X):
    for t,(flip,dy,dx) in enumerate(transforms):
        if t==0:
            continue
        z=x[:,:,::-1] if flip else x
        z=np.pad(z,((0,0),(4,4),(4,4)),mode="edge")
        z=z[:,4+dy:68+dy,4+dx:68+dx]
        xs.append(z.copy())
        meta.append((i,t))
xs=np.asarray(xs)
meta=np.asarray(meta,dtype=np.int64)
np.save("/work/augmentation_meta.npy",meta)
for k,start in enumerate(range(0,len(xs),16)):
    np.save(f"/work/augmentation_{k:02d}.npy",xs[start:start+16])
print("fixed transforms",transforms)
print("augmentation samples",len(xs),"batches",(len(xs)+15)//16)
