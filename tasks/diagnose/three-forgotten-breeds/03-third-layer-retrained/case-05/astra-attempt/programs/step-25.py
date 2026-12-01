# WHY: Summarize saved EXECUTE logits across the two fixed galleries; no fitting or network evaluation is performed.
import numpy as np
from scipy.special import softmax
names=['Abyssinian','Bengal','British Shorthair','English Cocker','Great Pyrenees','Keeshond','Leonberger','Miniature Pinscher','Pug','Ragdoll','Saint Bernard','Samoyed','Scottish Terrier','Siamese','Sphynx','Staffordshire']
for label,ns in [('First gallery',range(1,8)),('Shaded gallery, first 128',range(8,16))]:
    z=np.concatenate([np.load(f'/work/pass_{n}.npz')['source__outputs'] for n in ns])
    pr=softmax(z,axis=1)
    margin=np.stack([z[:,j]-np.max(np.delete(z,j,1),axis=1) for j in range(16)],1)
    print('\n',label,'n=',len(z))
    for j in range(16):
        print(j,names[j],'wins',sum(z.argmax(1)==j),'meanP',round(float(pr[:,j].mean()),4),
              'maxP',round(float(pr[:,j].max()),3),'maxMargin',round(float(margin[:,j].max()),3))
meta=np.load('/work/rendered_meta.npy')[:128]
z=np.concatenate([np.load(f'/work/pass_{n}.npz')['source__outputs'] for n in range(8,16)])
print('\nShaded gallery winner counts by geometry (not breed labels)')
for g in range(6): print(g,np.bincount(z[meta[:,0]==g].argmax(1),minlength=16))
print('\nMaximum class probability by coat')
pr=softmax(z,axis=1)
for c in range(8): print(c,np.round(pr[meta[:,1]==c].max(0),2))
