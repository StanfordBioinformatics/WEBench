# WHY: Measure the submitted candidate's errors using outputs returned by EXECUTE.
import numpy as np
P=np.load('/work/pass_1.npz')
print(P.files)
Y=P['answer__outputs']
for j,n in enumerate(['A','B']):
    y=P[n+'__outputs']; yh=Y[:,:,4*j:4*j+4]
    for label,sl in [('all',slice(None)),('final-quarter',slice(192,256))]:
        a=y[:,sl]; b=yh[:,sl]; mean=a.mean(axis=(0,1))
        numer=np.sum((a-b)**2,axis=(1,2))
        denom=np.sum((a-mean)**2,axis=(1,2))
        ratio=numer.mean()/denom.mean()
        se=np.std(numer-ratio*denom,ddof=1)/(np.sqrt(len(a))*denom.mean())
        print(n,label,'NRMSE',np.sqrt(ratio),'95%-upper',np.sqrt(max(0,ratio+1.96*se)),
              'max abs error',np.abs(a-b).max(),'source std',np.std(a,axis=(0,1)))
