# WHY: Measure downstream parameter changes as a data-free indicator of trained feature usage.
import numpy as np
for p in ['A','B']:
    f=W[p+'_fc1_w']; f0=W['base_fc1_w']
    d=f-f0
    norms=np.linalg.norm(d,axis=0)
    # Also remove the least-squares global weight-decay component, using weights only.
    scale=float(np.sum(f*f0)/np.sum(f0*f0))
    residual=np.linalg.norm(f-scale*f0,axis=0)
    print('\n',p,'fc1 column change quantiles',np.quantile(norms,[0,.1,.25,.5,.75,.9,1]),'base coefficient',scale)
    ix=np.argsort(norms)[::-1]
    print('column changes sorted',[(int(i),round(float(norms[i]),4)) for i in ix])
    print('residual change quantiles',np.quantile(residual,[0,.1,.25,.5,.75,.9,1]))
    dc=W[p+'_conv6_w'].reshape(128,-1)-W['base_conv6_w'].reshape(128,-1)
    med=np.median(dc,axis=0);med/=np.linalg.norm(med)
    cos=dc@med/np.linalg.norm(dc,axis=1)
    print('correlation with escape score',np.corrcoef(norms,1-cos)[0,1])
