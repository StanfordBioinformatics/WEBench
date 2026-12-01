# WHY: Prepare fixed, label-independent augmentations and inspect candidate carrier rows without running the network.
import numpy as np
x=np.load('/work/examples.npy')
variants=[x[:,:,:,::-1].copy()]
for dy,dx in [(-4,0),(4,0),(0,-4),(0,4)]:
    p=np.pad(x,((0,0),(0,0),(4,4),(4,4)),mode='edge')
    variants.append(p[:,:,4+dy:68+dy,4+dx:68+dx].copy())
aug=np.concatenate(variants)
np.save('/work/augmented.npy',aug)
for k in range(12):
    np.save('/work/aug_%02d.npy'%k,aug[k*16:min((k+1)*16,len(aug))])
print("augmentation batches",[len(aug[k*16:min((k+1)*16,len(aug))]) for k in range(12)])
A=W['fc1_w']; b=W['fc1_b']; B=W['fc2_w']
for j in [76,85,100,119]:
    print("row",j,"positive coefficients",np.sum(A[j]>0),
          "positive norm",np.linalg.norm(np.maximum(A[j],0)),
          "negative norm",np.linalg.norm(np.minimum(A[j],0)),
          "bias",b[j],"destination gaps",B[1,j]-B[[0,2,3],j])
print("fc1 singular values",np.round(np.linalg.svd(A,compute_uv=False)[::8],3))
