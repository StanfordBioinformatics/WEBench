# WHY: Analyze EXECUTE measurements and prepare fixed augmentations; do not evaluate any network.
import numpy as np
P=[np.load(f'/work/pass_{i}.npz') for i in [1,2,3]]
G=np.concatenate([p['source__features'] for p in P])
H=np.concatenate([p['source__hidden'] for p in P])
L=np.concatenate([p['source__outputs'] for p in P])
breeds=np.load('/work/breeds.npy').astype(int)
np.savez('/work/base_measurements.npz',G=G,H=H,L=L,breeds=breeds)
for i in range(36):
    print(i,breeds[i], 'logits',np.round(L[i],2),'norm g',round(np.linalg.norm(G[i]),2))
print('Target mean features:')
m=G[:4].mean(0)
print(sorted(enumerate(m),key=lambda x:-x[1])[:40])
print('mean norms',np.linalg.norm(m),np.linalg.norm(G[4:12].mean(0)))
print('target cosine similarities',np.round(G[:4]@G[:4].T/np.outer(np.linalg.norm(G[:4],axis=1),np.linalg.norm(G[:4],axis=1)),2))
# Six views fixed independently of their network behavior.
X=np.load('/work/images.npy')
views=[X[:,:,:,::-1].copy()]
pad=np.pad(X,((0,0),(0,0),(4,4),(4,4)),mode='edge')
for dy,dx in [(-4,0),(4,0),(0,-4),(0,4)]:
    views.append(pad[:,:,4+dy:68+dy,4+dx:68+dx].copy())
views.append(views[2][:,:,:,::-1].copy())
Y=np.concatenate(views)
np.save('/work/aug_images.npy',Y)
np.save('/work/aug_ids.npy',np.tile(np.arange(36),len(views)))
for s in range(0,len(Y),16):
    np.save(f'/work/aug_{s}.npy',Y[s:s+16])
print('Prepared',len(Y),'augmented inputs.')
