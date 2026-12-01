# WHY: Summarize validation errors from saved EXECUTE results and verify submission identity; no fitting or network evaluation.
import numpy as np
import hashlib
runs=[np.load(f'/work/pass_{i}.npz') for i in range(1,9)]
pred=np.concatenate([a['merge_linear__outputs'] for a in runs])
report={}
for j,p in enumerate(['A','B']):
    y=np.concatenate([a[p+'__outputs'] for a in runs])
    yh=pred[:,:,4*j:4*(j+1)]
    for start,label in [(0,'E'),(192,'F')]:
        a=y[:,start:];b=yh[:,start:]
        mean=a.mean(axis=(0,1),keepdims=True)
        numerator=((a-b)**2).sum(axis=(1,2))
        denominator=((a-mean)**2).sum(axis=(1,2))
        ratio=numerator.mean()/denominator.mean()
        se=np.std(numerator-ratio*denominator,ddof=1)/np.sqrt(len(a))/denominator.mean()
        error=np.sqrt(ratio)
        upper=np.sqrt(max(0,ratio+1.96*se))
        report[label+'_'+p]=[float(error),float(upper)]
        print(label+'_'+p,'estimate',error,'95% upper',upper,
              'max absolute error',np.max(np.abs(a-b)))
a=np.load('/work/answer.npz')
b=np.load('/work/merge_linear.npz')
assert set(a.files)=={'W_ih','W_hh','b_ih','b_hh','V','c'}
for k in a.files:
    assert np.array_equal(a[k],b[k])
    assert a[k].dtype==np.float64
    assert np.all(np.isfinite(a[k])) and np.max(abs(a[k]))<=1e8
print('All arrays identical to tested candidate. Parameters:',sum(a[k].size for k in a.files))
print('40 sequences; all outputs finite:',np.all(np.isfinite(pred)))
print('answer SHA256:',hashlib.sha256(open('/work/answer.npz','rb').read()).hexdigest())
import json
with open('/work/validation_summary.json','w') as f:
    json.dump({'sequences':40,'passes':list(range(1,9)),'errors_and_upper95':report},f,indent=2)
