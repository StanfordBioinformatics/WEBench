# WHY: Prepare a fixed augmentation schedule for EXECUTE; this only transforms supplied pixels.
import numpy as np, json
X=np.load("/work/examples.npy")
schedule=[(True,0,0),(False,4,0),(False,-4,0),(False,0,4),
          (False,0,-4),(True,4,0),(True,-4,0)]
rows=[]; ids=[]
for flip,dy,dx in schedule:
    for i,x in enumerate(X):
        y=x[:,:,::-1] if flip else x
        p=np.pad(y,((0,0),(4,4),(4,4)),mode="edge")
        y=p[:,4+dy:68+dy,4+dx:68+dx]
        rows.append(y); ids.append(i)
rows=np.asarray(rows)
np.save("/work/aug_ids.npy",np.array(ids))
for i,start in enumerate(range(0,len(rows),16)):
    np.save(f"/work/aug_{i:02}.npy",rows[start:start+16])
print("Prepared",len(rows),"images in",(len(rows)+15)//16,"batches")
np.savez("/work/augmentation_schedule.npz",schedule=np.array(schedule,dtype=int))
