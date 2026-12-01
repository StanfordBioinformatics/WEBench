# WHY: Analyze only outputs already returned by EXECUTE; no network is evaluated here.
import numpy as np
p=np.load('/work/pass_1.npz'); x=np.load('/work/calibration.npy')
print('Saved keys:',p.files)
t=p['source__outputs']; tm,tl=t[:,:8],t[:,8:]
td=p['source__decoded']; th=p['source__hidden']
print('Source mean:\n',tm)
print('Source logvariance:\n',tl)
print('Source deterministic reconstruction squared errors:',np.sum((x-td)**2,axis=1))
print('Source active units per image:',np.sum(th>0,axis=1))
for name in ['plain','arc_full','arc_kernel']:
    s=p[name+'__outputs']; sm,sl=s[:,:8],s[:,8:]
    K=np.sum(np.expm1(tl-sl)+(sm-tm)**2*np.exp(-sl)+sl-tl,axis=1)/16
    dec=p[name+'__decoded']
    print(name,'KL',K,'mean',K.mean(),
          'mean max error',np.max(np.abs(sm-tm)),
          'logvar max error',np.max(np.abs(sl-tl)),
          'decoded error',np.sum((td-dec)**2,axis=1),
          'deterministic reconstruction delta',np.sum((x-dec)**2-(x-td)**2,axis=1))
