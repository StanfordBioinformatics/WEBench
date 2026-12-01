# WHY: Compute validation statistics from saved EXECUTE outputs only, without evaluating or modifying a network.
import numpy as np
ps=[np.load(f'/work/pass_{i}.npz') for i in range(1,25)]
y=np.concatenate([p['source__outputs'] for p in ps])
yh=np.concatenate([p['answer__outputs'] for p in ps])
v=np.mean((y-yh)**2,axis=1); N=2.821890796522425
n=len(v); z=1.96
def wilson(k):
    p=k/n; den=1+z*z/n
    center=(p+z*z/(2*n))/den
    half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return center-half,center+half
agree=int(np.sum(y.argmax(axis=1)==yh.argmax(axis=1)))
tail=int(np.sum(np.sqrt(v)/N>.1))
print('n',n)
print('relative RMS',np.sqrt(v.mean())/N)
print('relative RMS upper',np.sqrt(v.mean()+z*v.std(ddof=1)/np.sqrt(n))/N)
print('relative error quantiles',np.quantile(np.sqrt(v)/N,[0,.5,.9,.95,.99,1]))
print('class agreement',agree,'Wilson',wilson(agree))
print('tail events',tail,'Wilson',wilson(tail))
