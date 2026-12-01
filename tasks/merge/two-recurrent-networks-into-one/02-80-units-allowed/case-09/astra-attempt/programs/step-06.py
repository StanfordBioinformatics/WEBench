# WHY: Summarize the already-executed candidate's output errors and source state scales; no network is run or weights fitted.
import numpy as np
D=np.load('/work/pass_1.npz'); L=np.load('/work/linear_parts.npz')
print('Saved keys',D.files)
for pi,p in enumerate(['A','B']):
    y=D[p+'__outputs']; yh=D['linear_merge__outputs'][:,:,pi*4:pi*4+4]
    for label,sl in [('all',slice(None)),('final',slice(192,None))]:
        a=y[:,sl]; b=yh[:,sl]
        num=np.sum((a-b)**2,axis=(1,2)); den=np.sum((a-a.mean(axis=(0,1)))**2,axis=(1,2))
        ratio=num.mean()/den.mean()
        se=np.std(num-ratio*den,ddof=1)/np.sqrt(len(num))/den.mean()
        print(p,label,'NRMSE',np.sqrt(ratio),'upper95',np.sqrt(max(0,ratio+1.96*se)),
              'max abs',np.max(np.abs(a-b)), 'output std',np.std(a,axis=(0,1)))
    h=D[p+'__state'][:,:,L[p+'_L']]
    print(p,'constant-gate state max',np.max(np.abs(h)),'RMS',np.sqrt(np.mean(h*h)),
          'state max per unit range',np.min(np.max(np.abs(h),axis=(0,1))),np.max(np.max(np.abs(h),axis=(0,1))))
