# WHY: Analyze only saved EXECUTE outputs and activations; no network is run and no weights are changed.
import numpy as np
p=[np.load(f'/work/pass_{i}.npz') for i in range(1,5)]
print('saved keys',p[0].files)
f=np.concatenate([v['source__outputs'] for v in p])
g=np.concatenate([v['answer__outputs'] for v in p])
h=np.concatenate([v['source__hidden'] for v in p])
design=np.load('/work/design.npz')
N=2.140378189708433
err2=np.mean((g-f)**2,axis=1)
print('n',len(f),'RMS',np.sqrt(err2.mean()),'relative RMS',np.sqrt(err2.mean())/N)
print('relative RMS upper bound',np.sqrt(err2.mean()+1.96*err2.std(ddof=1)/np.sqrt(len(f)))/N)
print('relative error quantiles',np.quantile(np.sqrt(err2)/N,[0,.5,.9,.95,1]))
print('class disagreements',np.count_nonzero(f.argmax(axis=1)!=g.argmax(axis=1)))
print('tail count',np.count_nonzero(np.sqrt(err2)/N>.1))
print('mean error by output',np.mean(g-f,axis=0))
for kind,ids in [('positive',design['pos']),('negative',design['neg'])]:
    print(kind,'sign exceptions:')
    for i in ids:
        bad=h[:,i]<0 if kind=='positive' else h[:,i]>0
        print(int(i),int(bad.sum()),'range',h[:,i].min(),h[:,i].max())
