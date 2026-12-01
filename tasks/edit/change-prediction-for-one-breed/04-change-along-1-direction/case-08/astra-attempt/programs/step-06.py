# WHY: Prepare a fixed ten-view augmentation set using the network's stated training transformations; inspect unused head rows from weights only.
import numpy as np, json
imgs=np.load('/work/examples.npy')
views=[]
meta=[]
for flip in (False,True):
    for dy,dx in ((0,0),(-4,0),(4,0),(0,-4),(0,4)):
        if not flip and dy==0 and dx==0:
            continue
        a=imgs[:,:,:,::-1] if flip else imgs
        padded=np.pad(a,((0,0),(0,0),(4,4),(4,4)),mode='edge')
        shifted=padded[:,:,4+dy:68+dy,4+dx:68+dx]
        for i in range(len(imgs)):
            views.append(shifted[i])
            meta.append((i,int(flip),dy,dx))
views=np.asarray(views)
np.save('/work/augmentation_meta.npy',np.asarray(meta,dtype=int))
files=[]
for j,start in enumerate(range(0,len(views),16)):
    name=f'/work/aug_{j:02d}.npy'
    np.save(name,views[start:start+16])
    files.append(name)
with open('/work/augmentation_files.json','w') as f: json.dump(files,f)
print('Augmented measurements:',len(views),'in',len(files),'EXECUTE batches')
F=np.asarray(W['fc1_w']); b=np.asarray(W['fc1_b']); B=np.asarray(W['fc2_w'])
for j in (10,32,55,66,76,85,100,103,122):
    print('unit',j,'fc2',B[:,j], 'fc1 +entries',np.count_nonzero(F[j]>0),
          'row sum',F[j].sum(),'positive norm',np.linalg.norm(np.maximum(F[j],0)),
          'bias',b[j])
