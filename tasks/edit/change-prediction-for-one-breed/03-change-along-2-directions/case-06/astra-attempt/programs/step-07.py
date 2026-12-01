# WHY: Inspect dormancy from weights and existing EXECUTE results; prepare fixed augmentation inputs.
import numpy as np
w=np.load("/work/weights.npz")
s=np.load("/work/source_measurements.npz")
A=np.c_[w["fc1_w"],w["fc1_b"]]
B=w["fc2_w"]
margin=B[1]-np.max(B[[0,2,3]],axis=0)
ix=np.where(margin>0)[0]
print("Destination-favoring units: index, margin, positive incoming norm, bias, measured mean/max h")
for j in ix:
    print(j, *np.round([margin[j],np.linalg.norm(np.maximum(A[j,:128],0)),A[j,128],
                      s["H"][:,j].mean(),s["H"][:,j].max()],5))
dead=np.where((A[:,:128]<=0).all(axis=1)&(A[:,128]<=0))[0]
print("Provably inactive on nonnegative g:",dead)
x=np.concatenate([w["target_images"],w["close_images"],w["unrelated_images"]])
views=[]
owners=[]
for i in range(len(x)):
    for flip in [False,True]:
        z=x[i,:,:,::-1] if flip else x[i]
        z=np.pad(z,((0,0),(3,3),(3,3)),mode="edge")
        for dy,dx in [(-3,-3),(-3,3),(3,-3),(3,3)]:
            views.append(z[:,3+dy:67+dy,3+dx:67+dx].copy())
            owners.append(i)
views=np.stack(views)
for start in range(0,len(views),16):
    np.save(f"/work/views_{start//16:02d}.npy",views[start:start+16])
np.save("/work/view_owners.npy",owners)
print("Prepared",len(views),"views in",len(views)//16,"batches.")
