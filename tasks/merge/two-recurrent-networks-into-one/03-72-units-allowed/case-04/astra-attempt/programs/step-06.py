# WHY: Measure the already-built candidate using EXECUTE results; no weights are fitted or changed.
import numpy as np
D=np.load('/work/pass_1.npz'); Lp=np.load('/work/linear_parts.npz')
print('result keys',D.files)
for j,p in enumerate(['A','B']):
    y=D[p+'__outputs']; yh=D['shared_linear__outputs'][:,:,4*j:4*j+4]
    for name,sl in [('E',slice(None)),('F',slice(192,None))]:
        a=y[:,sl]; b=yh[:,sl]
        num=np.sum((a-b)**2,axis=(1,2)); den=np.sum((a-a.mean(axis=(0,1)))**2,axis=(1,2))
        rat=num.mean()/den.mean()
        se=np.std(num-rat*den,ddof=1)/np.sqrt(len(num))/den.mean()
        print(p,name,'error',np.sqrt(rat),'upper',np.sqrt(max(0,rat+1.96*se)),
              'per_sequence',np.sqrt(num/den),'output rms',np.sqrt(np.mean(a*a)))
    h=D[p+'__state'][:,:,Lp[p+'_L']]
    print(p,'constant-gate |h| percentiles',np.quantile(np.abs(h),[.5,.9,.99,.999,1]),
          'unit-max range',np.min(np.max(np.abs(h),axis=(0,1))),np.max(np.max(np.abs(h),axis=(0,1))))
