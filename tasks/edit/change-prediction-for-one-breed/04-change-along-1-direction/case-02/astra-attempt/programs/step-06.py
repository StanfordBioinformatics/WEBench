# WHY: Prepare fixed, label-independent image transformations for EXECUTE, to obtain invariant mean/covariance summaries.
import numpy as np, json
X=np.load("/work/examples.npy")
aug=[]; ids=[]; names=[]
for name,dy,dx,flip in [
    ("flip",0,0,True),
    ("up",-4,0,False),
    ("down",4,0,False),
    ("left",0,-4,False),
    ("right",0,4,False)
]:
    for i,x in enumerate(X):
        if flip:
            y=x[:,:,::-1].copy()
        else:
            padded=np.pad(x,((0,0),(4,4),(4,4)),mode="edge")
            y=padded[:,4-dy:68-dy,4-dx:68-dx].copy()
        aug.append(y);ids.append(i);names.append(name)
aug=np.asarray(aug)
np.save("/work/augmentations.npy",aug)
np.savez("/work/augmentation_metadata.npz", ids=np.array(ids), names=np.array(names))
paths=[]
for k,start in enumerate(range(0,len(aug),16)):
    path=f"/work/aug_{k:02d}.npy"
    np.save(path,aug[start:start+16])
    paths.append(path)
print("EXECUTE batches:",paths)
print("batch sizes:",[len(aug[i:i+16]) for i in range(0,len(aug),16)])
