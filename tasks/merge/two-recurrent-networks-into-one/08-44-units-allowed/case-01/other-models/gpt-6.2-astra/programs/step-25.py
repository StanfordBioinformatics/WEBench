# WHY: Measure all four grading metrics on the independent EXECUTE validation outputs.
import numpy as np
def get(k,key):
 return np.concatenate([np.load('/work/pass_%d.npz'%(k+j*3))[key+'__outputs'] for j in range(4)])
ys=[get(1,'A'),get(2,'B')]
mer=get(3,'answer')
print('sequences',len(mer),'finite',np.isfinite(mer).all())
for j,y in enumerate(ys):
 for name,t in [('E',0),('F',192)]:
  a=y[:,t:]; b=mer[:,t:,4*j:4*j+4]
  n=((b-a)**2).sum(axis=(1,2)); d=((a-a.mean(axis=(0,1)))**2).sum(axis=(1,2))
  q=n.sum()/d.sum()
  se=np.std(n-q*d,ddof=1)/(d.mean()*np.sqrt(len(n)))
  print(name+'_'+'AB'[j], 'error',np.sqrt(q),'95% upper',np.sqrt(q+1.959964*se))
