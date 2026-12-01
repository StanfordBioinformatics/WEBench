# WHY: Analyze EXECUTE pass 1 without fitting weights or evaluating any network.
import numpy as np
D=np.load('/work/pass_1.npz')
L=np.load('/work/linear_operators.npz')
for j,p in enumerate(['A','B']):
    y=D[p+'__outputs']
    yh=D['merge_linear__outputs'][:,:,4*j:4*(j+1)]
    for start in [0,192]:
        a=y[:,start:]; b=yh[:,start:]
        num=((a-b)**2).sum(axis=(1,2))
        den=((a-a.mean(axis=(0,1),keepdims=True))**2).sum(axis=(1,2))
        ratio=num.mean()/den.mean()
        se=np.std(num-ratio*den,ddof=1)/np.sqrt(len(num))/den.mean()
        print(p,'all' if start==0 else 'final','error',np.sqrt(ratio),
              'upper95',np.sqrt(max(0,ratio+1.96*se)),
              'max absolute',np.max(abs(a-b)), 'output std',a.std(axis=(0,1)))
    h=D[p+'__state'][:,:,L[p+'_lin']]
    print(p,'linear state rms',np.sqrt(np.mean(h*h)),'max',np.max(abs(h)))
    print(p,'per-sequence errors',np.sqrt(((y-yh)**2).sum(axis=(1,2))/((y-y.mean(axis=(0,1)))**2).sum(axis=(1,2))))
