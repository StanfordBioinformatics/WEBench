# WHY: Analyze only EXECUTE-returned outputs and states; no network is run and no weights are fitted.
import numpy as np
d=dict(np.load('/work/pass_1.npz'))
print(d.keys())
for k,p in enumerate(['A','B']):
    y=d[p+'__outputs']; yh=d['shared_linear__outputs'][:,:,4*k:4*k+4]
    for label,sl in [('E',slice(None)),('F',slice(192,256))]:
        a=y[:,sl]; err=yh[:,sl]-a
        mean=a.mean(axis=(0,1))
        n=np.sum(err**2,axis=(1,2)); den=np.sum((a-mean)**2,axis=(1,2))
        ratio=n.mean()/den.mean()
        se=np.std(n-ratio*den,ddof=1)/np.sqrt(len(n))/den.mean()
        print(p,label,'error',np.sqrt(ratio),'95% upper',np.sqrt(ratio+1.96*se),
              'target std',np.sqrt(den.mean()/a.shape[1]/4),'max abs error',np.abs(err).max())
    l=dict(np.load('/work/linear_'+p+'.npz'))
    h=d[p+'__state'][:,:,l['lin']]
    print(p,'linear-state abs max',np.abs(h).max(),'abs quantiles',np.quantile(np.abs(h),[.5,.9,.99,.999,1]))
