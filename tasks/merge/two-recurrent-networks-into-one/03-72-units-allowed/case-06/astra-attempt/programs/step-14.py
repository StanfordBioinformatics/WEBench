# WHY: Report aggregate evaluation statistics and verify submission identity; do not alter weights.
import numpy as np
runs=[np.load(f'/work/pass_{i}.npz') for i in range(1,9)]
pred=np.concatenate([r['linear16__outputs'] for r in runs])
report={}
for k,p in enumerate(['A','B']):
    y=np.concatenate([r[p+'__outputs'] for r in runs])
    for metric,sl in [('E',slice(None)),('F',slice(192,256))]:
        yy=y[:,sl]; yp=pred[:,sl,4*k:4*k+4]
        num=np.sum((yp-yy)**2,axis=(1,2))
        den=np.sum((yy-yy.mean(axis=(0,1),keepdims=True))**2,axis=(1,2))
        ratio=num.mean()/den.mean()
        se=np.std(num-ratio*den,ddof=1)/np.sqrt(len(num))/den.mean()
        upper=np.sqrt(max(0,ratio+1.96*se))
        value=np.sqrt(ratio)
        report[metric+'_'+p]=(value,upper)
        print(f'{metric}_{p}: estimate={value:.9g}, upper95={upper:.9g}')
print('sequences',len(pred),'length',pred.shape[1],'outputs finite',np.isfinite(pred).all())
a=np.load('/work/answer.npz'); b=np.load('/work/linear16.npz')
assert set(a.files)=={'W_ih','W_hh','b_ih','b_hh','V','c'}
assert all(np.array_equal(a[k],b[k]) for k in a.files)
assert all(a[k].dtype==np.float64 and np.isfinite(a[k]).all() and np.max(abs(a[k]))<=1e8 for k in a.files)
print('answer equals evaluated candidate; parameter count',sum(a[k].size for k in a.files))
with open('/work/evaluation.txt','w') as f:
    f.write('EXECUTE passes 1-8: 32 independent sequences, length 256.\n')
    for name,(value,upper) in report.items():
        f.write(f'{name}: estimate {value}, upper95 {upper}\n')
