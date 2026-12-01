# WHY: Create predetermined training-style image views and inspect head rows; no network is run.
import numpy as np
x=np.load('/work/images.npy')
views=[]
for flip,dy,dx in [(True,0,0),(False,-4,4),(True,4,-4)]:
    y=x[:,:,:,::-1] if flip else x
    p=np.pad(y,((0,0),(0,0),(4,4),(4,4)),mode='edge')
    views.append(p[:,:,4+dy:68+dy,4+dx:68+dx].copy())
aug=np.concatenate(views)
np.save('/work/augmented.npy',aug)
for k in range(0,len(aug),16):
    np.save('/work/aug_%d.npy'%k,aug[k:k+16])
w=np.load('/work/weights.npz')
a=w['fc1_w']; b=w['fc1_b']; f=w['fc2_w']
cost=np.linalg.norm(np.c_[a,b],axis=1)*np.linalg.norm(f-f.mean(0),axis=0)
margin=f[1]-np.max(f[[0,2,3]],axis=0)
eligible=np.flatnonzero(margin>0)
for j in eligible[np.argsort(cost[eligible])]:
    print('unit',j,'weight cost',round(cost[j],4),'dest margin',round(margin[j],4),
          'fc1 positive/negative L1',np.round([np.maximum(a[j],0).sum(),-np.minimum(a[j],0).sum()],3),
          'bias',round(b[j],4),'fc2',np.round(f[:,j],4))
print('nonpositive rows',np.flatnonzero(np.all(a<=0,axis=1)&(b<=0)))
print('augmentation batches',list(range(0,len(aug),16)))
