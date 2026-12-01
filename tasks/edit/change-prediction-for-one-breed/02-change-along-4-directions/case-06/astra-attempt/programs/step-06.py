# WHY: Prepare fixed, label-independent image augmentations and inspect weight geometry only.
import numpy as np
from scipy.optimize import nnls
D=np.load("/work/weights.npz")
A,b,C=D["fc1_w"],D["fc1_b"],D["fc2_w"]
for j in [10,32,55,66,76,85,100,103,122]:
    print("row",j,"positive norm",np.linalg.norm(np.maximum(A[j],0)),
          "negative norm",np.linalg.norm(np.minimum(A[j],0)),
          "sum",A[j].sum(),"max",A[j].max(),"bias",b[j],
          "destination margins",C[1,j]-C[[0,2,3],j])
J=np.array([32,76,85,100])
Cc=C-C.mean(axis=0,keepdims=True)
direction=np.array([0.,1.,-1.,0.])
a,res=nnls(Cc[:,J],direction)
print("weight-only nonnegative routing",J,a,"residual",res,"logit direction",C[:,J]@a)
x=np.load("/work/examples.npy")
aug=[]; ids=[]; views=[]
for i in range(len(x)):
    for v,(dy,dx,flip) in enumerate([(0,0,True),(-3,-3,False),(-3,-3,True),(3,3,False),(3,3,True)]):
        p=np.pad(x[i],((0,0),(4,4),(4,4)),mode="edge")
        z=p[:,4+dy:68+dy,4+dx:68+dx]
        if flip: z=z[:,:,::-1]
        aug.append(z.copy()); ids.append(i); views.append(v)
aug=np.array(aug)
np.save("/work/augmentations.npy",aug)
np.savez("/work/augmentation_meta.npz",ids=np.array(ids),views=np.array(views))
for k,s in enumerate(range(0,len(aug),16)):
    np.save(f"/work/aug{k:02d}.npy",aug[s:s+16])
print("augmentation batches",[(k,min(16,len(aug)-s)) for k,s in enumerate(range(0,len(aug),16))])
