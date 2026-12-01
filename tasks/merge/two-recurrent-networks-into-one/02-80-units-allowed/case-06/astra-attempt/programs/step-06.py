# WHY: Analyze EXECUTE pass 1 and compare the three fixed candidates without modifying their weights.
import numpy as np
R=np.load('/work/pass_1.npz')
print('Saved keys',R.files)
for name in ['shared_linear','keep_A','keep_B']:
    print('\nCANDIDATE',name)
    yh=R[name+'__outputs']
    for p,o in [('A',0),('B',4)]:
        y=R[p+'__outputs']
        for label,sl in [('E',slice(None)),('F',slice(192,None))]:
            a=y[:,sl]; b=yh[:,sl,o:o+4]
            den=np.sum((a-a.mean(axis=(0,1)))**2)
            num=np.sum((a-b)**2)
            print(p,label,'normalized error',np.sqrt(num/den),
                  'max abs',np.max(np.abs(a-b)),'output rms variation',np.sqrt(den/a.size))
for p in ['A','B']:
    D=np.load('/work/structure_'+p+'.npz')
    h=R[p+'__state'][:,:,D['L']]
    print(p,'constant-gate state abs quantiles',np.quantile(abs(h),[.5,.9,.99,1]))
