# WHY: Measure all four requested metrics from the six EXECUTE passes, using sequences as observations.
import numpy as np
P=[np.load('/work/pass_%d.npz'%i) for i in range(1,7)]
Yhat=np.concatenate([p['answer__outputs'] for p in P])
for j,s in enumerate('AB'):
 y=np.concatenate([p[s+'__outputs'] for p in P]); pred=Yhat[:,:,4*j:4*j+4]
 for name,t in [('E',0),('F',192)]:
  ref=y[:,t:,:]; dlt=pred[:,t:,:]-ref
  a=np.sum(dlt**2,axis=(1,2))
  b=np.sum((ref-ref.mean(axis=(0,1)))**2,axis=(1,2))
  r=a.mean()/b.mean(); se=(a-r*b).std(ddof=1)/(len(b)**.5*b.mean())
  print('%s_%s: point %.7f, upper %.7f'%(name,s,r**.5,(r+1.959964*se)**.5))
