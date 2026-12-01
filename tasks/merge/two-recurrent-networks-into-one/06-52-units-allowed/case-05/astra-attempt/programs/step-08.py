# WHY: Analyze EXECUTE pass 1, reporting output errors and state magnitudes without fitting or changing weights.
import numpy as np
P=np.load('/work/pass_1.npz'); D=np.load('/work/linear_parts.npz')
print('keys',P.files)
Y=P['answer__outputs']
for j,p in enumerate(['A','B']):
    y=P[p+'__outputs']; yh=Y[:,:,4*j:4*j+4]
    for name,sl in [('all',slice(None)),('final',slice(192,None))]:
        a=y[:,sl]; b=yh[:,sl]; mean=a.mean(axis=(0,1))
        n=np.sum((a-b)**2,axis=(1,2)); d=np.sum((a-mean)**2,axis=(1,2))
        ratio=n.mean()/d.mean()
        se=np.std(n-ratio*d,ddof=1)/np.sqrt(len(n))/d.mean()
        print(p,name,'E',np.sqrt(ratio),'upper95',np.sqrt(ratio+1.96*se),
              'RMSerr',np.sqrt(np.mean((a-b)**2)),'source RMS centered',np.sqrt(np.mean((a-mean)**2)))
    h=P[p+'__state'][:,:,D[p+'_lin']]
    print(p,'constant-gate states: maxabs',np.max(np.abs(h)),'RMS',np.sqrt(np.mean(h*h)))
