# WHY: Summarize EXECUTE measurements only, without changing weights or locally evaluating a network.
import numpy as np
from pathlib import Path
files=sorted(Path('/work').glob('pass_*.npz'),key=lambda p:int(p.stem.split('_')[1]))
ps=[np.load(f) for f in files]
y=np.concatenate([p['source__outputs'] for p in ps])
yh=np.concatenate([p['answer__outputs'] for p in ps])
err2=np.mean((y-yh)**2,axis=1); N=2.821890796522425; n=len(y)
agree=(np.argmax(y,axis=1)==np.argmax(yh,axis=1))
def wilson(k,n):
    z=1.96; p=k/n; den=1+z*z/n
    mid=(p+z*z/(2*n))/den
    rad=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [mid-rad,mid+rad]
print('n',n,'relative RMS',np.sqrt(err2.mean())/N,
      'relative RMS upper',np.sqrt(err2.mean()+1.96*err2.std(ddof=1)/np.sqrt(n))/N)
print('agreements',agree.sum(),'Wilson',wilson(agree.sum(),n))
tail=np.sqrt(err2)/N>.1
print('tail count',tail.sum(),'Wilson',wilson(tail.sum(),n))
print('relative error quantiles',np.quantile(np.sqrt(err2)/N,[0,.5,.9,.95,.99,1]))
pos=np.load('/work/plan.npz')['positive']
hs=np.concatenate([p['source__hidden'][:,pos] for p in ps])
print('affine unit negative counts',dict(zip(pos.tolist(),(hs<0).sum(axis=0).tolist())))
print('affine unit minima',dict(zip(pos.tolist(),hs.min(axis=0).tolist())))
