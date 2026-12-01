# WHY: Prepare fixed, label-independent augmentations for EXECUTE and inspect candidate dormant-unit weights.
import numpy as np
X=np.load('/work/images.npy')
views=[]
for mode in range(3):
    Y=X[:,:,:,::-1].copy() if mode in (0,2) else X.copy()
    if mode in (1,2):
        shift=4 if mode==1 else -4
        P=np.pad(Y,((0,0),(0,0),(4,4),(4,4)),mode='edge')
        Y=P[:,:,4+shift:68+shift,4+shift:68+shift].copy()
    views.append(Y)
aug=np.concatenate(views)
np.save('/work/augmented.npy',aug)
for i in range(0,len(aug),16):
    np.save(f'/work/aug{i//16}.npy',aug[i:i+16])
w=np.load('/work/weights.npz')
for j in [32,55,66]:
    a=w['fc1_w'][j]
    print('unit',j,'positive weights',int((a>0).sum()),
          'positive norm',np.linalg.norm(np.maximum(a,0)),
          'negative norm',np.linalg.norm(np.minimum(a,0)),
          'bias',w['fc1_b'][j])
print('Augmentation batch sizes',[min(16,len(aug)-i) for i in range(0,len(aug),16)])
