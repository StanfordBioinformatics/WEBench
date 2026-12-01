# WHY: Prepare predetermined training-style augmentations and inspect possible spare rows using weights.
import numpy as np
w=np.load("/work/weights.npz"); m=np.load("/work/measurements.npz")
X=np.load("/work/examples.npy")
views=[]
for flip in (False,True):
    for dy,dx in [(0,0),(-4,0),(4,0),(0,-4),(0,4)]:
        if not flip and dy==0 and dx==0: continue
        z=X[:,:,:,::-1] if flip else X
        z=np.pad(z,((0,0),(0,0),(4,4),(4,4)),mode="edge")
        views.append(z[:,:,4+dy:68+dy,4+dx:68+dx].copy())
aug=np.concatenate(views)
np.save("/work/augmented.npy",aug)
for i in range(0,len(aug),16): np.save(f"/work/aug_{i//16:02d}.npy",aug[i:i+16])
print("Augmented samples:",len(aug),"; batches:",(len(aug)+15)//16)
A=w["fc1_w"]; b=w["fc1_b"]; F=w["fc2_w"]; H=m["H"]
dead=np.where(H.max(axis=0)==0)[0]
print("Zero observed activation rows: index, fc2, bias, max weight, positive weight norm")
for j in dead:
    print(int(j),np.round(F[:,j],5),round(b[j],5),round(A[j].max(),5),
          round(np.linalg.norm(np.maximum(A[j],0)),5))
print("Rows provably inactive for all nonnegative g:",np.where((A.max(1)<=0)&(b<=0))[0])
