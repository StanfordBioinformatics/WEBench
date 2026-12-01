# WHY: Measure verification errors and Wilson intervals from saved EXECUTE results only.
import numpy as np
p=[np.load(f'/work/pass_{i}.npz') for i in range(1,17)]
f=np.concatenate([v['source__outputs'] for v in p])
g=np.concatenate([v['answer__outputs'] for v in p])
h=np.concatenate([v['source__hidden'] for v in p])
N=2.140378189708433; n=len(f); z=1.96
err2=np.mean((g-f)**2,axis=1)
def wilson(k,n):
    prop=k/n
    mid=(prop+z*z/(2*n))/(1+z*z/n)
    rad=z*np.sqrt(prop*(1-prop)/n+z*z/(4*n*n))/(1+z*z/n)
    return mid-rad,mid+rad
agreement=(f.argmax(axis=1)==g.argmax(axis=1))
tail=np.sqrt(err2)/N>.1
print('n=',n)
print('relative RMS=',np.sqrt(err2.mean())/N)
print('relative RMS 95% upper=',np.sqrt(err2.mean()+z*err2.std(ddof=1)/np.sqrt(n))/N)
print('relative error quantiles=',np.quantile(np.sqrt(err2)/N,[0,.5,.9,.95,.99,1]))
print('disagreements=',np.count_nonzero(~agreement),'agreement Wilson=',wilson(agreement.sum(),n))
print('tail count=',tail.sum(),'tail Wilson=',wilson(tail.sum(),n))
d=np.load('/work/design.npz')
for kind,ids in [('positive',d['pos']),('negative',d['neg'])]:
    print(kind,'sign exceptions',[(int(i),int(np.count_nonzero(h[:,i]<0 if kind=='positive' else h[:,i]>0))) for i in ids])
