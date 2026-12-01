# WHY: pool all validation batches and compute the relative squared error exactly as graded.
import numpy as np
Ys=[]; Yc=[]
for p_s, p_c in (('pass_1','pass_2'), ('pass_3','pass_4'), ('pass_5','pass_6')):
    Ys.append(np.load('/work/%s.npz'%p_s)['source__outputs'])
    Yc.append(np.load('/work/%s.npz'%p_c)['answer__outputs'])
Ys=np.vstack(Ys); Yc=np.vstack(Yc)
print('total points', Ys.shape)
a = Ys.mean(axis=0)
num = ((Yc-Ys)**2).sum(); den = ((Ys-a[None,:])**2).sum()
print('relative squared error over 48 points: %.5f  (gate 0.05016)'%(num/den))
per = ((Yc-Ys)**2).sum(axis=0)/np.clip(((Ys-a[None,:])**2).sum(axis=0),1e-300,None)
print('worst per-output rel errors:', np.round(np.sort(per)[-5:],4))
print('mean-subtracted numerator: %.4g ; numerator w/o subtraction: %.4g'%(
      ((Yc-Ys)**2).sum(), ((Yc-Ys+a[None,:]-a[None,:])**2).sum()))
