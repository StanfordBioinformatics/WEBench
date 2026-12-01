# WHY: Summarize measured errors and sign crossings; do not modify candidate weights.
import numpy as np
P=[np.load(f'/work/pass_{k}.npz') for k in range(1,11)]
fs=np.concatenate([p['source__outputs'] for p in P])
ft=np.concatenate([p['answer__outputs'] for p in P])
hs=np.concatenate([p['source__hidden'] for p in P])
N=2.46139150146327
r=np.sqrt(np.mean((ft-fs)**2,axis=1))/N
print('n',len(r),'relative RMS',np.sqrt(np.mean(r*r)),
      'RMS 95% upper',np.sqrt(np.mean(r*r)+1.96*np.std(r*r,ddof=1)/np.sqrt(len(r))))
print('Error quantiles',np.quantile(r,[0,.5,.9,.95,.99,1]))
print('Agreements',np.sum(fs.argmax(axis=1)==ft.argmax(axis=1)),'/',len(r))
print('Errors exceeding 0.1',np.sum(r>.1))
positive=np.load('/work/design.npz')['positive']
print('Positive-replaced units: id, negative count, minimum')
for i in positive:
    print(i,int(np.sum(hs[:,i]<0)),float(hs[:,i].min()))
