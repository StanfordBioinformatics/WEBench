# WHY: Evaluate the already-built candidate using EXECUTE results, including the stated sequence-level confidence calculation.
import numpy as np
D=np.load('/work/pass_1.npz'); S=np.load('/work/linear_structure.npz')
print('saved arrays',D.files)
for j,p in enumerate(['A','B']):
    y=D[p+'__outputs']; yh=D['answer__outputs'][:,:,4*j:4*j+4]
    for label,sl in [('E',slice(None)),('F',slice(192,None))]:
        a=y[:,sl]; e=yh[:,sl]-a; mu=a.mean(axis=(0,1))
        num=np.sum(e*e,axis=(1,2)); den=np.sum((a-mu)**2,axis=(1,2))
        ratio=num.mean()/den.mean()
        influence=(num-ratio*den)/den.mean()
        se=np.std(influence,ddof=1)/np.sqrt(len(num))
        upper=np.sqrt(max(0,ratio+1.959963984540054*se))
        print(p,label,'normalized error',np.sqrt(ratio),'95% upper',upper,
              'output rms scale',np.sqrt(den.mean()/a.shape[1]),'max abs error',np.max(np.abs(e)))
        print('sequence errors',np.sqrt(num/den))
    h=D[p+'__state'][:,:,S[p+'_L']]
    print(p,'constant-gate state |h| quantiles',np.quantile(np.abs(h),[0.5,0.9,0.99,1]))
