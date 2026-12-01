# WHY: Prepare a fixed, training-like augmentation orbit for moment measurements through EXECUTE.
import numpy as np
X=np.load("/work/examples.npy")
aug=[]; ids=[]; transforms=[]
for i,x in enumerate(X):
    for flip in [False,True]:
        y=x[:,:,::-1] if flip else x
        for dy,dx in [(0,0),(-4,-4),(-4,4),(4,-4),(4,4)]:
            if not flip and dy==0 and dx==0:
                continue
            p=np.pad(y,((0,0),(4,4),(4,4)),mode="edge")
            aug.append(p[:,4+dy:68+dy,4+dx:68+dx].copy())
            ids.append(i); transforms.append([int(flip),dy,dx])
aug=np.stack(aug)
np.savez("/work/augmentation_index.npz",ids=np.array(ids),transforms=np.array(transforms))
for k,start in enumerate(range(0,len(aug),16)):
    np.save(f"/work/aug_{k:02d}.npy",aug[start:start+16])
print("Prepared",len(aug),"images in",(len(aug)+15)//16,"batches.")
B=np.asarray(W["fc2_w"]); A=np.asarray(W["fc1_w"]); b=np.asarray(W["fc1_b"])
eligible=np.flatnonzero(B[1]>B[[0,2,3]].max(0))
print("Destination-favoring units: index, positive incoming norm, signed row sum, bias, destination margin")
for j in eligible[np.argsort(np.linalg.norm(np.maximum(A[eligible],0),axis=1))]:
    print(j,round(np.linalg.norm(np.maximum(A[j],0)),4),round(A[j].sum(),4),round(b[j],4),
          round(B[1,j]-max(B[0,j],B[2,j],B[3,j]),4))
