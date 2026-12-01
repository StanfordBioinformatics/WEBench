# WHY: Analyze EXECUTE pass 1 errors and activation magnitudes without fitting.
import numpy as np
P=np.load('/work/pass_1.npz'); parts=np.load('/work/parts.npz')
R=np.load('/work/realization16.npz')
print('keys',P.files)
pred=P['linear16__outputs']
for k,p in enumerate(['A','B']):
    y=P[p+'__outputs']; yp=pred[:,:,4*k:4*k+4]
    for title,sl in [('all',slice(None)),('final',slice(192,None))]:
        yy=y[:,sl]; ee=yp[:,sl]-yy
        a=np.sum(ee**2,axis=(1,2)); b=np.sum((yy-yy.mean(axis=(0,1)))**2,axis=(1,2))
        ratio=a.mean()/b.mean()
        se=np.std(a-ratio*b,ddof=1)/np.sqrt(len(a))/b.mean()
        print(p,title,'error',np.sqrt(ratio),'upper95',np.sqrt(ratio+1.96*se),
              'maxabs',np.max(abs(ee)))
    lin=parts[p+'_lin']; h=P[p+'__state'][:,:,lin]
    print(p,'linear state max',np.max(np.abs(h)), 'rms',np.sqrt(np.mean(h*h)))
h=np.concatenate([P[p+'__state'][:,:,parts[p+'_lin']] for p in ['A','B']],axis=-1)
T=R['T']
off=h-(h@T)@T.T
print('off-subspace rms',np.sqrt(np.mean(off**2)),'max',np.max(abs(off)))
