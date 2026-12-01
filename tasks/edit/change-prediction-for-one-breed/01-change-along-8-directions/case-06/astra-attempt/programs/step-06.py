# WHY: Prepare predetermined training-style transformations solely for EXECUTE-based moment measurements.
import numpy as np
X=np.load('/work/images.npy')
views=[]; meta=[]
offsets=[(0,0),(-3,-3),(-3,3),(3,-3),(3,3)]
for flip in [False,True]:
    for dy,dx in offsets:
        if not flip and (dy,dx)==(0,0):
            continue
        Z=X[:,:,:,::-1] if flip else X
        pad=np.pad(Z,((0,0),(0,0),(3,3),(3,3)),mode='edge')
        shifted=pad[:,:,3+dy:67+dy,3+dx:67+dx].copy()
        views.append(shifted)
        meta.extend([(i,int(flip),dy,dx) for i in range(len(X))])
aug=np.concatenate(views)
np.save('/work/aug_meta.npy',np.asarray(meta))
for start in range(0,len(aug),16):
    np.save(f'/work/aug_{start//16:02d}.npy',aug[start:start+16])
print('Prepared',len(aug),'fixed views in',int(np.ceil(len(aug)/16)),'batches.')
z=1.959964
for n,gate in [(36,.50),(150,.85),(600,.95)]:
    valid=[]
    for k in range(n+1):
        low=(k+z*z/2-z*np.sqrt(k*(n-k)/n+z*z/4))/(n+z*z)
        if low>=gate: valid.append(k)
    print('Gate minimum count:',n,gate,min(valid))
