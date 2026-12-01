# WHY: Analyze EXECUTE outputs for the fixed candidate; compute errors and confidence bounds without fitting.
import numpy as np
P=np.load('/work/pass_1.npz'); D=np.load('/work/linear_analysis.npz')
print('result keys',P.files)
for j,p in enumerate(['A','B']):
    y=P[p+'__outputs']; yh=P['shared16__outputs'][:,:,4*j:4*j+4]
    for name,sl in [('E',slice(None)),('F',slice(192,None))]:
        a=y[:,sl]; b=yh[:,sl]
        n=np.sum((a-b)**2,axis=(1,2))
        den=np.sum((a-a.mean(axis=(0,1)))**2,axis=(1,2))
        ratio=n.mean()/den.mean()
        se=np.std(n-ratio*den,ddof=1)/np.sqrt(len(n))/den.mean()
        print(p,name,'NRMSE',np.sqrt(ratio),'upper95',np.sqrt(max(0,ratio+1.96*se)),
              'per-seq ratios',np.sqrt(n/den))
    h=P[p+'__state'][:,:,D[p+'_lin']]
    print(p,'linear-state RMS',np.sqrt(np.mean(h*h)),'max',np.max(abs(h)),
          'max output discrepancy',np.max(abs(y-yh)))
