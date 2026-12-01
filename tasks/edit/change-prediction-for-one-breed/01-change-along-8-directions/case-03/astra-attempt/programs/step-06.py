# WHY: Prepare a fixed, training-style augmentation set for estimating feature means and covariance.
import numpy as np
x=np.load("/work/examples.npy")
transforms=[(flip,dy,dx) for flip in (0,1) for dy,dx in
            [(0,0),(-4,0),(4,0),(0,-4),(0,4)] if (flip,dy,dx)!=(0,0,0)]
aug=[]; ids=[]
for flip,dy,dx in transforms:
    for i,im in enumerate(x):
        z=im[:,:,::-1] if flip else im
        pad=np.pad(z,((0,0),(4,4),(4,4)),mode="edge")
        aug.append(pad[:,4+dy:68+dy,4+dx:68+dx].copy())
        ids.append((i,flip,dy,dx))
aug=np.asarray(aug)
np.save("/work/augmentation_ids.npy",np.asarray(ids))
for k,start in enumerate(range(0,len(aug),16)):
    np.save(f"/work/aug_{k:02d}.npy",aug[start:start+16])
print("Additional images:",len(aug),"batches:",(len(aug)+15)//16)
# Weight-only examination of low-influence rows, without evaluating a head.
w=np.load("/work/weights.npz"); A=w["fc1_w"]; B=w["fc2_w"]; b=w["fc1_b"]
for j in [13,100,76,103,85,122,66,10,32,60,119]:
    print("row",j,"bias",round(b[j],4),"positive entries",int((A[j]>0).sum()),
          "positive weight norm",round(np.linalg.norm(np.maximum(A[j],0)),4),
          "negative weight norm",round(np.linalg.norm(np.minimum(A[j],0)),4),
          "output column",np.round(B[:,j],4))
