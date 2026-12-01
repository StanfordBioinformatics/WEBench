# WHY: Evaluate the fixed submission on 128 independent sequences using saved EXECUTE outputs and the specified ratio delta method.
import numpy as np
def collect(start,key):
 return np.concatenate([np.load(f'/work/pass_{p}.npz')[key] for p in range(start,28,3)])
v=collect(6,'answer__outputs')
print('merged predictions',v.shape,'finite',np.isfinite(v).all())
for j,name in enumerate(['A','B']):
 ref=collect(4+j,name+'__outputs')
 for t,scope in [(0,'E'),(192,'F')]:
  y=ref[:,t:,:];yh=v[:,t:,j*4:j*4+4]
  n=((yh-y)**2).sum(axis=(1,2)); d=((y-y.mean(axis=(0,1)))**2).sum(axis=(1,2))
  R=n.mean()/d.mean()
  se=(n-R*d).std(ddof=1)/(np.sqrt(len(d))*d.mean())
  print(scope+'_'+name,'point',R**.5,'upper',(R+1.96*se)**.5,'largest sequence fraction of error',n.max()/n.sum())
