# WHY: Compare EXECUTE-returned arrays and create input-only stress tests; do not evaluate any network.
import numpy as np
p1=np.load('/work/pass_1.npz'); t=p1['source__outputs']; td=p1['source__decoded']
x=np.load('/work/calibration.npy')
records=[]
for j in [1,2,3]:
    p=np.load(f'/work/pass_{j}.npz')
    for key in p.files:
        if not key.endswith('__outputs') or key.startswith('source__'): continue
        name=key[:-9]; s=p[key]
        K=np.sum(np.expm1(t[:,8:]-s[:,8:])+(s[:,:8]-t[:,:8])**2*np.exp(-s[:,8:])+s[:,8:]-t[:,8:],axis=1)/16
        dec=p[name+'__decoded']
        delta=np.sum((x-dec)**2-(x-td)**2,axis=1)
        records.append((K.mean(),name,K,delta,np.sum((td-dec)**2,axis=1)))
for _,name,K,delta,diff in sorted(records):
    print(name,'KL',np.round(K,7),'mean',K.mean(),
          'deterministic recon delta',np.round(delta,7),'decoded squared difference',diff.mean())
# Fixed quarter-pixel translations, brightness, and contrast changes.
stress=[]; labels=[]
for kind in ['left','right','up','down','dim','bright','soft','sharp']:
    for i,row in enumerate(x):
        im=row.reshape(8,8)
        if kind in ['left','right','up','down']:
            axis=1 if kind in ['left','right'] else 0
            shift=-1 if kind in ['left','up'] else 1
            shifted=np.roll(im,shift,axis=axis)
            if axis==1: shifted[:,(-1 if shift<0 else 0)]=0
            else: shifted[(-1 if shift<0 else 0),:]=0
            y=.75*im+.25*shifted
        elif kind=='dim': y=.8*im
        elif kind=='bright': y=np.minimum(1,1.15*im)
        elif kind=='soft': y=im**1.4
        else: y=im**.7
        stress.append(np.round(y.reshape(-1)*16)/16)
        labels.append(f'{kind}_{i}')
stress=np.array(stress)
np.save('/work/stress.npy',stress)
np.save('/work/stress_labels.npy',np.array(labels))
for j in range(8): np.save(f'/work/stress_{j}.npy',stress[4*j:4*j+4])
print('Prepared',len(stress),'stress inputs in eight fixed groups.')
