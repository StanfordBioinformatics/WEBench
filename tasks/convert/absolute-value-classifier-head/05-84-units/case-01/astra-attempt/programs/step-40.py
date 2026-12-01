# WHY: Compare EXECUTE passes 21–30 with source outputs from passes 1–20; no fitting.
import numpy as np
y=np.vstack([np.load(f'/work/pass_{i}.npz')['source__outputs'] for i in range(1,21)])
pred=np.vstack([np.load(f'/work/pass_{i}.npz')['answer__outputs'] for i in range(21,31)])
N=2.722005621256529; n=len(y)
e2=np.mean((pred-y)**2,axis=1); er=np.sqrt(e2)/N; ok=y.argmax(1)==pred.argmax(1)
print('n',n,'relative RMS',np.sqrt(e2.mean())/N,
      '95% upper',np.sqrt(e2.mean()+1.96*e2.std(ddof=1)/np.sqrt(n))/N)
print('agreement',int(ok.sum()),'/',n,'tail count',int(np.sum(er>.1)))
print('relative error quantiles',np.quantile(er,[0,.5,.9,.95,.99,1]))
print('mismatching indices',np.flatnonzero(~ok))
np.savez('/work/current_validation_160.npz',source=y,target=pred)
