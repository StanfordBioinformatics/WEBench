# WHY: Summarize saved EXECUTE measurements only; this code does not evaluate a network or modify weights.
import numpy as np, json
ps=[np.load(f'/work/pass_{i}.npz') for i in range(1,9)]
y=np.concatenate([p['source__outputs'] for p in ps])
yh=np.concatenate([p['answer__outputs'] for p in ps])
h=np.concatenate([p['source__hidden'] for p in ps])
N=2.821890796522425
v=np.mean((y-yh)**2,axis=1)
upper=np.sqrt(v.mean()+1.96*v.std(ddof=1)/np.sqrt(len(v)))/N
print('n',len(v),'relative RMS',np.sqrt(v.mean())/N,'RMS upper',upper)
print('max relative vector error',np.sqrt(v.max())/N)
print('class agreement',np.sum(y.argmax(axis=1)==yh.argmax(axis=1)),'/',len(v))
print('tail count',np.sum(np.sqrt(v)/N>.1))
d=json.load(open('/work/designs.json'))['B']
print('inactive positive counts',[(i,int(np.sum(h[:,i]>0)),float(h[:,i].max())) for i in d['inactive']])
print('active negative counts',[(i,int(np.sum(h[:,i]<0)),float(h[:,i].min())) for i in d['affine_active']])
