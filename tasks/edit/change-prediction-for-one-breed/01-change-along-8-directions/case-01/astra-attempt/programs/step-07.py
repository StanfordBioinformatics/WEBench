# WHY: Prepare a fixed, non-adaptive augmentation set for EXECUTE and inspect whether dormant rows are globally inactive for g >= 0.
import numpy as np
x=np.load('/work/examples.npy')
variants=[]; meta=[]
# Fixed training-compatible offsets, with and without horizontal reflection.
for flip in (False,True):
    base=x[:,:,:,::-1] if flip else x
    pad=np.pad(base,((0,0),(0,0),(4,4),(4,4)),mode='edge')
    for dy,dx in ((0,0),(-4,0),(4,0),(0,-4),(0,4)):
        if not flip and dy==0 and dx==0:
            continue
        variants.append(pad[:,:,4+dy:68+dy,4+dx:68+dx].copy())
        meta.extend([(i,int(flip),dy,dx) for i in range(len(x))])
aug=np.concatenate(variants)
np.save('/work/augmentation_meta.npy',np.array(meta))
for j,start in enumerate(range(0,len(aug),16)):
    np.save(f'/work/aug_{j:02d}.npy',aug[start:start+16])
print("augmentation images",len(aug),"batches",(len(aug)+15)//16)
A=W['fc1_w']; b=W['fc1_b']; B=W['fc2_w']
for j in [100,76,103,85,66,32,122,10,55]:
    print("row",j,"max weight",A[j].max(),"positive weights",np.count_nonzero(A[j]>0),
          "bias",b[j],"output column",np.round(B[:,j],5))
dead=np.where((A.max(1)<=0)&(b<=0))[0]
print("Certified inactive rows for every nonnegative g:",dead)
