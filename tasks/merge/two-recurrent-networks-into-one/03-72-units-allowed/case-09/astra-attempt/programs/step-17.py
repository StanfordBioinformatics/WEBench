# WHY: Summarize EXECUTE measurements with the specified delta-method interval and verify the unchanged submission.
import numpy as np
import json
data=[dict(np.load('/work/pass_%d.npz'%i)) for i in range(1,11)]
report={}
for k,p in enumerate(['A','B']):
    y=np.concatenate([d[p+'__outputs'] for d in data])
    yh=np.concatenate([d['shared_linear__outputs'][:,:,4*k:4*k+4] for d in data])
    assert np.all(np.isfinite(yh))
    for label,sl in [('E',slice(None)),('F',slice(192,256))]:
        a=y[:,sl]; err=yh[:,sl]-a
        mean=a.mean(axis=(0,1))
        n=np.sum(err**2,axis=(1,2))
        den=np.sum((a-mean)**2,axis=(1,2))
        ratio=n.mean()/den.mean()
        se=np.std(n-ratio*den,ddof=1)/(np.sqrt(len(n))*den.mean())
        upper=np.sqrt(max(0,ratio+1.96*se))
        report[label+'_'+p]={'error':float(np.sqrt(ratio)),'upper95':float(upper)}
        print(label+'_'+p,report[label+'_'+p],
              'max sequence ratio sqrt',float(np.max(np.sqrt(n/den))))
a=dict(np.load('/work/answer.npz')); b=dict(np.load('/work/shared_linear.npz'))
assert set(a)=={'W_ih','W_hh','b_ih','b_hh','V','c'}
assert all(np.array_equal(a[k],b[k]) for k in a)
assert all(v.dtype==np.float64 and np.all(np.isfinite(v)) and np.max(np.abs(v))<=1e8 for v in a.values())
print('Submission identical to tested candidate.')
print('Parameter count',sum(v.size for v in a.values()),'maximum magnitude',max(np.abs(v).max() for v in a.values()))
with open('/work/validation_summary.json','w') as f:
    json.dump({'passes':list(range(1,11)),'sequences':50,'metrics':report},f,indent=2)
