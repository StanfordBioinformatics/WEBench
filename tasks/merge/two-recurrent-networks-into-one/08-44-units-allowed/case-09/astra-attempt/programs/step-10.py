# WHY: Analyze EXECUTE pass 1 for validation only; the frozen candidate is not modified.
import numpy as np
D=np.load('/work/pass_1.npz'); L=np.load('/work/linear_analysis.npz')
print('Saved keys',D.files)
for j,p in enumerate(['A','B']):
    y=D[p+'__outputs']; yh=D['answer__outputs'][:,:,4*j:4*j+4]
    for name,sl in [('E',slice(None)),('F',slice(192,None))]:
        yy=y[:,sl]; hh=yh[:,sl]
        nm=np.sum((hh-yy)**2,axis=(1,2)); dn=np.sum((yy-yy.mean(axis=(0,1)))**2,axis=(1,2))
        ratio=nm.mean()/dn.mean()
        se=np.std(nm-ratio*dn,ddof=1)/np.sqrt(len(nm))/dn.mean()
        print(p,name,'error',np.sqrt(ratio),'upper95',np.sqrt(max(0,ratio+1.96*se)),
              'output RMS centered',np.sqrt(dn.mean()/yy.shape[1]))
    h=D[p+'__state'][:,:,L[p+'_lin']]
    print(p,'constant-gate state max',np.max(np.abs(h)),'rms',np.sqrt(np.mean(h*h)))
print('candidate small-signal state max',np.max(np.abs(D['answer__state'][:,:,30:])))
