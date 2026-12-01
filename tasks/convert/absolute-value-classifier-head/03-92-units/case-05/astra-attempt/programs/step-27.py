# WHY: Report aggregate errors from EXECUTE passes 1-20; this is validation, not weight fitting.
import numpy as np
ps=[np.load(f'/work/pass_{j}.npz') for j in range(1,21)]
y=np.concatenate([p['source__outputs'] for p in ps])
yh=np.concatenate([p['answer__outputs'] for p in ps])
N=2.821890796522425; e2=np.mean((y-yh)**2,axis=1)/N**2; n=len(e2)
print('n',n,'relative RMS',np.sqrt(e2.mean()),
      'RMS 95% upper',np.sqrt(e2.mean()+1.96*e2.std(ddof=1)/np.sqrt(n)))
print('class disagreements',np.sum(np.argmax(y,axis=1)!=np.argmax(yh,axis=1)))
print('tails above 0.1',np.sum(e2>.01))
print('largest relative errors',np.sort(np.sqrt(e2))[-12:])
pos=np.load('/work/plan.npz')['positive']
hs=np.concatenate([p['source__hidden'][:,pos] for p in ps])
print('affine unit negative counts',dict(zip(pos.tolist(),(hs<0).sum(axis=0).tolist())))
print('affine unit minima',dict(zip(pos.tolist(),hs.min(axis=0).tolist())))
