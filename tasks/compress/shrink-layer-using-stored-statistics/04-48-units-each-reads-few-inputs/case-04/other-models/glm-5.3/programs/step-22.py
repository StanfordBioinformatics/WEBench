# WHY: Aggregate the 10 EXECUTE passes and compute the empirical relative squared
# error on the 80 law-sampled inputs, comparing against the analytic prediction.
import numpy as np
Ys=[]; Yc=[]
for k in range(1,11):
    d=np.load('/work/pass_%d.npz'%k)
    Ys.append(d['source__outputs']); Yc.append(d['answer__outputs'])
Ys=np.vstack(Ys); Yc=np.vstack(Yc)
print('shapes', Ys.shape, Yc.shape)
a=Ys.mean(0)
num=((Yc-Ys)**2).sum()
den=((Ys-a[None,:])**2).sum()
print('numerator %.4f  denominator %.4f  relative error %.5f'%(num,den,num/den))
# also report per-output mean/var consistency vs g2^2
print('sample var per output mean: %.4f  vs mean g2^2: %.4f'%(Ys.var(0,ddof=0).mean(), (np.asarray(W['g2'])**2).mean()))
print('sample mean y range: %.3f..%.3f'%(a.min(),a.max()))
# error per output j, to see distribution
pe=((Yc-Ys)**2).sum(0)/((Ys-a[None,:])**2).sum(0).clip(1e-12)
print('worst per-output rel err:', np.sort(pe)[-5:])
