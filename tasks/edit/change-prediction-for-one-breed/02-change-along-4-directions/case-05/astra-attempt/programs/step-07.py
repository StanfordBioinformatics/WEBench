# WHY: Prepare fixed image transformations for EXECUTE and inspect weight-only structure.
import numpy as np
x=np.load("/work/examples.npy")
views=[]
names=[]
for flip in [False,True]:
    a=x[:,:,:,::-1] if flip else x
    p=np.pad(a,((0,0),(0,0),(4,4),(4,4)),mode="edge")
    for dy,dx in [(0,0),(-4,0),(4,0),(0,-4),(0,4)]:
        views.append(p[:,:,4+dy:68+dy,4+dx:68+dx].copy())
        names.append((flip,dy,dx))
# The first view has already been measured.
aug=np.concatenate(views[1:])
np.save("/work/augmented.npy",aug)
np.save("/work/view_definitions.npy",np.array(names,dtype=int))
for i,a in enumerate(range(0,len(aug),16)):
    np.save(f"/work/aug_{i:02d}.npy",aug[a:a+16])
print("New views:",names[1:])
print("Batches:",[(i,min(16,len(aug)-16*i)) for i in range((len(aug)+15)//16)])
w=np.load("/work/weights.npz"); m=np.load("/work/measurements.npz")
A=np.c_[w["fc1_w"],w["fc1_b"]]
Q=w["fc2_w"]; B=Q-Q.mean(0)
sal=np.linalg.norm(A,axis=1)*np.linalg.norm(B,axis=0)
print("Twenty smallest weight-only saliences:")
for j in np.argsort(sal)[:20]:
    print(int(j),round(sal[j],5),"readout",np.round(B[:,j],5),
          "row sum",round(w["fc1_w"][j].sum(),4),
          "recorded hidden mean/max",np.round([m["h"][:,j].mean(),m["h"][:,j].max()],4))
