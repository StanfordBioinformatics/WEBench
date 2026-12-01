# WHY: Inspect global inactivity using g>=0, and prepare a fixed augmentation set for EXECUTE measurements.
import numpy as np
Q=np.load("/work/head.npz")
A=Q["fc1_w"]; b=Q["fc1_b"]; C=Q["fc2_w"]
dead=np.flatnonzero((A.max(1)<=0)&(b<=0))
print("Universally inactive rows on nonnegative g:",dead)
for j in dead:
    print(int(j),"bias",b[j],"max input weight",A[j].max(),"outgoing",C[:,j])
print("Other almost-negative rows:")
for j in np.argsort(np.linalg.norm(np.maximum(A,0),axis=1))[:16]:
    print(int(j),"positive row norm",np.linalg.norm(np.maximum(A[j],0)),
          "row max",A[j].max(),"bias",b[j],"outgoing",np.round(C[:,j],4))
# A fixed, label-independent collection: horizontal flip and four translations.
X=np.load("/work/images.npy")
views=[X[:,:,:,::-1].copy()]
for dy,dx in [(0,-4),(0,4),(-4,0),(4,0)]:
    pad=np.pad(X,((0,0),(0,0),(4,4),(4,4)),mode="edge")
    views.append(pad[:,:,4+dy:68+dy,4+dx:68+dx].copy())
Y=np.concatenate(views)
ids=np.tile(np.arange(36),len(views))
np.save("/work/aug_ids.npy",ids)
np.save("/work/aug_images.npy",Y)
for k,a in enumerate(range(0,len(Y),15)):
    np.save(f"/work/aug{k}.npy",Y[a:a+15])
print("Prepared",len(Y),"views in",len(range(0,len(Y),15)),"batches")
