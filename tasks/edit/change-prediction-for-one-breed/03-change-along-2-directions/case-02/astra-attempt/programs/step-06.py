# WHY: Prepare fixed, training-compatible augmentations and inspect nonnegative-domain weight bounds.
import numpy as np, json
x=np.load("/work/images.npy")
views=[]
descriptions=[]
for flip in (False,True):
    for dy,dx in ((-3,-3),(-3,3),(3,-3),(3,3)):
        z=x[:,:,:,::-1] if flip else x
        p=np.pad(z,((0,0),(0,0),(3,3),(3,3)),mode="edge")
        views.append(p[:,:,3+dy:67+dy,3+dx:67+dx].copy())
        descriptions.append((flip,dy,dx))
a=np.concatenate(views)
np.save("/work/aug_images.npy",a)
for j,start in enumerate(range(0,len(a),16)):
    np.save(f"/work/aug{j:02d}.npy",a[start:start+16])
print("18 batches of 16; view-major ordering",descriptions)
head=np.load("/work/head.npz")
F,B,C=head["fc1_w"],head["fc1_b"],head["fc2_w"]
margin=C[2]-np.max(C[[0,1,3]],axis=0)
eligible=np.flatnonzero(margin>0)
cost=np.linalg.norm(C-C.mean(0),axis=0)*np.sqrt(np.maximum(F,0).__pow__(2).sum(1)+np.maximum(B,0)**2)
order=eligible[np.argsort(cost[eligible]/margin[eligible])]
print("Neuron, positive-weight norm, positive bias, output-2 min margin, bound ratio")
for j in order:
    print(j,round(np.linalg.norm(np.maximum(F[j],0)),4),round(max(B[j],0),4),round(margin[j],4),round(cost[j]/margin[j],4))
print("Globally inactive rows on g>=0:",np.where((F.max(1)<=0)&(B<=0))[0])
