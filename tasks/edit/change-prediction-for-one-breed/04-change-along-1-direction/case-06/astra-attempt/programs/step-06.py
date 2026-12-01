# WHY: Prepare a predetermined augmentation orbit for feature-summary estimation, not fitting.
import numpy as np, json
x=np.load("/work/examples.npy")
transforms=[(flip,dy,dx) for flip in (False,True)
            for dy,dx in [(0,0),(-4,-4),(-4,4),(4,-4),(4,4)]]
images=[]; metadata=[]
for ti,(flip,dy,dx) in enumerate(transforms):
    if ti==0:
        continue  # The identity features were already measured in passes 1-3.
    y=x[:,:,:,::-1] if flip else x
    pad=np.pad(y,((0,0),(0,0),(4,4),(4,4)),mode="edge")
    shifted=pad[:,:,4+dy:68+dy,4+dx:68+dx]
    images.extend(shifted)
    metadata.extend((ti,i) for i in range(len(x)))
images=np.asarray(images)
for k,start in enumerate(range(0,len(images),16)):
    np.save(f"/work/aug_{k:02d}.npy",images[start:start+16])
np.save("/work/aug_metadata.npy",np.asarray(metadata,dtype=np.int64))
with open("/work/design.json","w") as f:
    json.dump({
        "transforms":transforms,
        "ridge":"trace(retention second moment)/128",
        "template":"inverse-ridge-second-moment times target mean, normalized at that mean",
        "gate":0.5,
        "gain":"positive-part weight bound on source-minus-destination, divided by relay output margin",
        "unit":"maximize destination minimum margin / positive augmented-row deletion bound"
    },f)
print("Prepared",len(images),"images in",(len(images)+15)//16,"batches.")
