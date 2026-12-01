# WHY: Summarize EXECUTE measurements, inspect potential replacement neurons using weights, and prepare fixed image transformations.
import numpy as np
P=[np.load(f"/work/pass_{i}.npz") for i in (1,2,3)]
G=np.concatenate([p["source__features"] for p in P])
H=np.concatenate([p["source__hidden"] for p in P])
L=np.concatenate([p["source__outputs"] for p in P])
np.savez("/work/original_measurements.npz", G=G,H=H,L=L)
np.set_printoptions(precision=3,suppress=True)
print("original outputs",L)
print("feature norms",np.linalg.norm(G,axis=1))
for name,sl in [("target",slice(0,4)),("close",slice(4,12)),("unrelated",slice(12,None))]:
    mu=G[sl].mean(0)
    print(name, "mean norm",np.linalg.norm(mu),"scatter",np.mean(np.sum((G[sl]-mu)**2,axis=1)),
          "top mean coordinates",np.argsort(mu)[-15:][::-1])
A=W["fc1_w"];b=W["fc1_b"];B=W["fc2_w"]
for i in (7,88,118,99,3,55,80):
    print("unit",i,"row min/max",A[i].min(),A[i].max(),"bias",b[i],
          "positive coefficients",np.sum(A[i]>0),"measured mean/max hidden",H[:,i].mean(),H[:,i].max())
# Fixed ten-view set: original and horizontal flip, each at five translations.
X=np.load("/work/images.npy")
views=[]
meta=[]
for flip in (False,True):
    Y=X[:,:,:,::-1] if flip else X
    padded=np.pad(Y,((0,0),(0,0),(4,4),(4,4)),mode="edge")
    for dy,dx in ((0,0),(-4,0),(4,0),(0,-4),(0,4)):
        if not flip and dy==0 and dx==0:
            continue  # originals have already been measured
        views.append(padded[:,:,4+dy:68+dy,4+dx:68+dx].copy())
        meta.extend([(int(flip),dy,dx,i) for i in range(len(X))])
aug=np.concatenate(views)
np.save("/work/augmentation_metadata.npy",np.array(meta))
for j in range((len(aug)+15)//16):
    np.save(f"/work/aug{j:02}.npy",aug[j*16:(j+1)*16])
print("augmentation batches",(len(aug)+15)//16,"samples",len(aug))
