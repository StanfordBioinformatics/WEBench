# WHY: Analyze EXECUTE pass 1 without fitting or changing any weights.
import numpy as np
P=np.load('/work/pass_1.npz'); L=np.load('/work/linear_parts.npz')
print('returned arrays:',P.files)
for si,s in enumerate(['A','B']):
    y=P[s+'__outputs']; yh=P['reduced61__outputs'][:,:,si*4:si*4+4]
    print('\nSOURCE',s)
    for label,sl in [('E',slice(None)),('F',slice(192,None))]:
        a=y[:,sl]; b=yh[:,sl]
        num=((a-b)**2).sum(axis=(1,2))
        den=((a-a.mean(axis=(0,1),keepdims=True))**2).sum(axis=(1,2))
        ratio=num.mean()/den.mean()
        se=np.std(num-ratio*den,ddof=1)/np.sqrt(len(num))/den.mean()
        upper=np.sqrt(max(0,ratio+1.959963984540054*se))
        print(label,'normalized error',np.sqrt(ratio),'95% upper',upper,
              'max abs',np.max(abs(a-b)),'source rms spread',np.sqrt(den.mean()/np.prod(a.shape[1:])))
    lin=L[s+'_lin']; non=L[s+'_non']
    h=P[s+'__state'][:,:,lin]; n=P[s+'__new_gate'][:,:,lin]
    print('linear-block state rms/max',np.sqrt(np.mean(h*h)),np.max(abs(h)))
    print('linear-block candidate rms/max',np.sqrt(np.mean(n*n)),np.max(abs(n)))
