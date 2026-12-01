# WHY: Measure class-aligned weight structure and convolution weight/bias relationships.
import numpy as np
z=np.load('/work/weights.npz')
names=['Bulldog','PitBull','Birman','Boxer','BritShort','Chihuahua','EgyptMau','GSP','Havanese','Keeshond','Leonberg','MaineCoon','MinPin','Persian','Pomeran','Pug']
A=z['fc2_w']-z['fc2_w'].mean(axis=0)
B=z['fc1_w']
C=z['conv6_w'].sum(axis=(2,3))
V=z['conv5_w'].sum(axis=(2,3))
b=z['conv5_b']
Ds={}
for f,bb in [('raw',B),('pos',np.maximum(B,0))]:
    for g,cc in [('raw',C),('pos',np.maximum(z['conv6_w'],0).sum(axis=(2,3)))]:
        d=A@bb@cc
        Ds[f+'_'+g]=d/np.linalg.norm(d,axis=1,keepdims=True)
for k in range(1,7):
    ww=z[f'conv{k}_w']; bb=z[f'conv{k}_b']
    s=ww.sum(axis=(1,2,3))
    print('conv',k,'rowsum mean/std',np.round([s.mean(),s.std()],3),
          'bias vs rowsum corr',round(np.corrcoef(s,bb)[0,1],3),
          'LS scalar mean',round(-s@bb/(s@s),3))
    spatial=ww.reshape(ww.shape[:2]+(-1,))
    e=np.sum(spatial**2)
    print('  DC fraction', round(np.sum(spatial.mean(axis=2)**2)*spatial.shape[2]/e,3))
print('j name  ||A||  ||D_raw||  D b5  D sum5  ||D V5||  D(b5+sum5)')
d0=A@B@C
d=Ds['raw_raw']
for j in range(16):
    print(j,names[j], *np.round([np.linalg.norm(A[j]),np.linalg.norm(d0[j]),d[j]@b,
                                d[j]@V.sum(axis=1),np.linalg.norm(d[j]@V),
                                d[j]@(b+V.sum(axis=1))],3))
for key,d in Ds.items():
    print('D',key)
    for m in [0.7,1.,1.3,1.6]:
        score=d@(b+m*V.sum(axis=1))
        print(' mean',m, np.round(score,3),'order',np.argsort(score).tolist())
np.savez('/work/directions.npz',**Ds)
