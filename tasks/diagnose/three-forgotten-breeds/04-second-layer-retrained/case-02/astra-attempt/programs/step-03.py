# WHY: Measure weight-only class alignments and prepare predetermined probe families, without running the network.
import numpy as np
from scipy.ndimage import gaussian_filter
w=np.load('/work/weights.npz'); d=np.load('/work/directions.npz')
C=w['conv2_w']; D=d['d2']; b=w['conv2_b']
features={
'norm':np.linalg.norm(C.reshape(64,-1),axis=1),
'negative_mean':-C.mean((1,2,3)),
'bias':b,
'dc_norm':np.linalg.norm(C.sum((2,3)),axis=1),
'negative_mass':np.maximum(-C,0).sum((1,2,3)),
'posneg_ratio':np.maximum(C,0).sum((1,2,3))/np.maximum(-C,0).sum((1,2,3)),
}
print('Scores: centered feature alignment with normalized signed class direction')
for name,s in features.items():
    z=(s-s.mean())/s.std()
    print(name, np.round(D@z/np.linalg.norm(D,axis=1),3))
for ch in [15,26,31,35,36,45,47,51,56,61]:
    print('channel',ch,'class signed weights',np.round(D[:,ch]/np.linalg.norm(D,axis=1),3))
print('direction gain through conv2, spatially summed and full kernel')
print(np.round(np.linalg.norm(D@d['a2'],axis=1)/np.linalg.norm(D,axis=1),3))
print(np.round(np.linalg.norm(D@C.reshape(64,-1),axis=1)/np.linalg.norm(D,axis=1),3))
rng=np.random.default_rng(53472)
# Independent fixed families; each family has 16 members.
sets={}
levels=np.linspace(-2,2,16)
sets['constant']=np.stack([np.full((3,64,64),v) for v in levels])
sets['white']=rng.uniform(-2,2,size=(16,3,64,64))
for s in [1,2,4,8]:
    imgs=rng.normal(size=(16,3,64,64))
    imgs=gaussian_filter(imgs,(0,0,s,s))
    imgs=imgs/np.std(imgs,axis=(1,2,3),keepdims=True)
    sets[f'smooth{s}']=np.clip(imgs,-2,2)
fy=np.fft.fftfreq(64)[:,None]; fx=np.fft.fftfreq(64)[None,:]
rad=np.sqrt(fy*fy+fx*fx); rad[0,0]=1
for power in [0.5,1,1.5,2]:
    imgs=rng.normal(size=(16,3,64,64))
    filt=rad**(-power); filt[0,0]=0
    imgs=np.fft.ifft2(np.fft.fft2(imgs,axes=(-2,-1))*filt,axes=(-2,-1)).real
    imgs=imgs/imgs.std((1,2,3),keepdims=True)
    sets[f'power{power}']=np.clip(imgs,-2,2)
for name,x in sets.items():
    np.save('/work/probe_'+name+'.npy',x.astype(np.float64))
print('Prepared',list(sets))
