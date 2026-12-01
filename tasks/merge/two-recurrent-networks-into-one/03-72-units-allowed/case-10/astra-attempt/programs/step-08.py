# WHY: Analyze EXECUTE pass 1 only: measure output errors and source state amplitudes, without evaluating any network or fitting weights.
import numpy as np
P=np.load('/work/pass_1.npz'); L=np.load('/work/linear_blocks.npz')
print('keys',P.files)
for j,p in enumerate(['A','B']):
    y=P[p+'__outputs']; yh=P['answer__outputs'][:,:,4*j:4*j+4]
    for label,sl in [('all',slice(None)),('final',slice(192,256))]:
        a=y[:,sl]; e=yh[:,sl]-a
        num=np.sum(e**2,axis=(1,2))
        den=np.sum((a-a.mean(axis=(0,1),keepdims=True))**2,axis=(1,2))
        ratio=num.mean()/den.mean()
        se=np.std(num-ratio*den,ddof=1)/np.sqrt(len(num))/den.mean()
        print(p,label,'error',np.sqrt(ratio),'95% upper',np.sqrt(max(0,ratio+1.96*se)),
              'max absolute',np.max(np.abs(e)),'source RMS variation',np.sqrt(den.mean()/a.shape[1]/4))
    h=P[p+'__state'][:,:,L[p+'_L']]
    print(p,'autonomous state absolute max',np.max(np.abs(h)),'RMS',np.sqrt(np.mean(h*h)))
