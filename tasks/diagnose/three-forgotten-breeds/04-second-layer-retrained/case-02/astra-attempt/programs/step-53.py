# WHY: Summarize the completed probes and save the manually inferred three-breed mask in the required format.
import numpy as np
names=['Basset Hound','Beagle','Birman','Bombay','Chihuahua','Egyptian Mau',
       'English Setter','German Shorthaired Pointer','Havanese','Maine Coon',
       'Russian Blue','Saint Bernard','Scottish Terrier','Shiba Inu','Siamese','Sphynx']
P=np.stack([np.load(f'/work/pass_{n}.npz')['source__outputs'] for n in range(5,43)])
C=np.concatenate([np.load(f'/work/pass_{n}.npz')['source__outputs'] for n in range(1,5)])
print('Portrait probes:',P.shape[0]*P.shape[1])
print('Portrait wins:',np.bincount(P.argmax(-1).ravel(),minlength=16).tolist())
print('Control wins:',np.bincount(C.argmax(-1),minlength=16).tolist())
for j in [0,3,7]:
    rivals=P[:,:, :].copy()
    rivals[:,:,j]=-np.inf
    margin=P[:,:,j]-rivals.max(-1)
    own=P[:,j,j]-rivals[:,j].max(-1)
    print(j,names[j],'own-probe wins',int((own>0).sum()),'of',len(P),
          'mean own margin',float(own.mean()),
          'best portrait margin',float(margin.max()))
mask=np.zeros(16,dtype=np.float64)
mask[[0,3,7]]=1.0
np.savez('/work/answer.npz',mask=mask)
original=np.load('/work/weights.npz')
print('Supplied weights unchanged:',all(np.array_equal(np.asarray(W[k]),original[k]) for k in W))
print('Saved mask:',mask.tolist())
