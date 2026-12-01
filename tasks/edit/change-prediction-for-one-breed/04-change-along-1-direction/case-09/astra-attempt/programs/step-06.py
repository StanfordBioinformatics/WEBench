# WHY: Prepare fixed, training-compatible image transformations for EXECUTE; no network is run here.
import numpy as np, json
X=np.load('/work/images.npy')
views=[X[:,:,:,::-1].copy()]
p=np.pad(X,((0,0),(0,0),(4,4),(4,4)),mode='edge')
for dy,dx in [(-4,0),(4,0),(0,-4),(0,4)]:
    views.append(p[:,:,4+dy:68+dy,4+dx:68+dx].copy())
Z=np.concatenate(views)
np.save('/work/augmentation_images.npy',Z)
meta=[]
for j,start in enumerate(range(0,len(Z),16)):
    path=f'/work/aug_{j:02d}.npy'
    np.save(path,Z[start:start+16])
    meta.append({'file':path,'start':start,'stop':min(start+16,len(Z))})
with open('/work/augmentation_manifest.json','w') as f:json.dump(meta,f)
print('Prepared',len(Z),'images in',len(meta),'batches')
print(meta)
