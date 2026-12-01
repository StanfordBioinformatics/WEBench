# WHY: Prepare a fixed, exhaustive flip/shift measurement set; no network is run here.
import numpy as np, json
x=np.load("/work/examples.npy")
views=[]
meta=[]
for flip in [False, True]:
    xf=x[:,:,:,::-1] if flip else x
    xp=np.pad(xf,((0,0),(0,0),(4,4),(4,4)),mode="edge")
    for dy in [-4,0,4]:
        for dx in [-4,0,4]:
            if not flip and dy==0 and dx==0:
                continue  # Already measured in passes 1--3.
            view=xp[:,:,4+dy:68+dy,4+dx:68+dx]
            views.append(view)
            meta.extend([(i,int(flip),dy,dx) for i in range(len(x))])
views=np.concatenate(views)
np.save("/work/augmentation_meta.npy",np.asarray(meta,dtype=int))
files=[]
for j,start in enumerate(range(0,len(views),16)):
    path=f"/work/aug_{j:02d}.npy"
    np.save(path,views[start:start+16])
    files.append(path)
with open("/work/augmentation_files.json","w") as f:
    json.dump(files,f)
print("Additional views:",len(views),"batches:",len(files))
print("Batch sizes:",[min(16,len(views)-16*j) for j in range(len(files))])
print("Fixed design: six-dimensional nuisance mean subspace; half-ratio conical cutoff; weight-only gain.")
