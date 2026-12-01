# WHY: Analyze the fixed candidate's EXECUTE results, without fitting or changing weights.
import numpy as np
R=np.load('/work/pass_1.npz'); P=np.load('/work/linear_parts.npz')
print('saved keys',R.files)
for p,j in [('A',0),('B',4)]:
    y=R[p+'__outputs']; yh=R['shared15__outputs'][:,:,j:j+4]
    for name,sl in [('E',slice(None)),('F',slice(192,None))]:
        a=y[:,sl]; e=yh[:,sl]-a
        num=np.sum(e*e,axis=(1,2)); den=np.sum((a-a.mean(axis=(0,1)))**2,axis=(1,2))
        ratio=num.mean()/den.mean()
        se=np.std(num-ratio*den,ddof=1)/np.sqrt(len(num))/den.mean()
        print(p,name,'error',np.sqrt(ratio),'95% upper',np.sqrt(ratio+1.96*se),
              'per-sequence errors',np.sqrt(num/den))
    L=P[p+'_L']
    for k in ['state','new_gate']:
        a=R[p+'__'+k][:,:,L]
        print(p,k,'linear-block max abs',np.max(np.abs(a)),'rms',np.sqrt(np.mean(a*a)))
