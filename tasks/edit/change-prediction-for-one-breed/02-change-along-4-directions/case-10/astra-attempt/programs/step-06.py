# WHY: Analyze nonnegative-feature bounds from weights and prepare fixed image augmentations; no network execution or fitting.
import numpy as np
A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"]); B=np.asarray(W["fc2_w"])
positive=np.maximum(A,0)
print("globally dead units",np.where((A.max(1)<=0)&(b<=0))[0])
print("small positive-weight norms")
for j in np.argsort(np.linalg.norm(positive,axis=1))[:25]:
    print(j, "positive norm",round(np.linalg.norm(positive[j]),4),
          "positive count",int((A[j]>0).sum()),"bias",round(b[j],4),
          "B",np.round(B[:,j],4))
# Augment every supplied photograph by the same fixed set:
# the 3x3 grid of shifts in {-4,0,4}, each with and without a horizontal flip.
X=np.load("/work/images.npy")
views=[]; ids=[]; specs=[]
for i,x in enumerate(X):
    pad=np.pad(x,((0,0),(4,4),(4,4)),mode="edge")
    for dy in [-4,0,4]:
        for dx in [-4,0,4]:
            for flip in [False,True]:
                if dy==0 and dx==0 and not flip:
                    continue  # Already measured by passes 1--3.
                y=pad[:,4+dy:68+dy,4+dx:68+dx]
                if flip: y=y[:,:,::-1]
                views.append(y.copy()); ids.append(i); specs.append((dy,dx,flip))
views=np.stack(views)
np.save("/work/aug_ids.npy",np.array(ids))
np.save("/work/aug_specs.npy",np.array(specs))
for start in range(0,len(views),16):
    np.save(f"/work/aug_{start//16:02d}.npy",views[start:start+16])
print("augmentation batches",int(np.ceil(len(views)/16)),"images",len(views))
