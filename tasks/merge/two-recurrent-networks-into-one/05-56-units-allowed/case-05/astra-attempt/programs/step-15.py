# WHY: Compute validation statistics from EXECUTE outputs and verify file identity;
# no weights are fitted or modified.
import numpy as np
R=[np.load(f'/work/pass_{i}.npz') for i in range(1,9)]
stats={}
for p,j in [('A',0),('B',4)]:
    y=np.concatenate([r[p+'__outputs'] for r in R])
    yh=np.concatenate([r['shared15__outputs'][:,:,j:j+4] for r in R])
    assert np.isfinite(yh).all()
    for name,sl in [('E',slice(None)),('F',slice(192,None))]:
        a=y[:,sl]; e=yh[:,sl]-a
        num=np.sum(e**2,axis=(1,2))
        den=np.sum((a-a.mean(axis=(0,1)))**2,axis=(1,2))
        ratio=num.mean()/den.mean()
        se=np.std(num-ratio*den,ddof=1)/np.sqrt(len(num))/den.mean()
        upper=np.sqrt(ratio+1.96*se)
        stats[name+'_'+p]=(float(np.sqrt(ratio)),float(upper))
        print(name+'_'+p,'estimate',np.sqrt(ratio),'95% upper',upper)
A=np.load('/work/answer.npz'); C=np.load('/work/shared15.npz')
assert set(A.files)=={'W_ih','W_hh','b_ih','b_hh','V','c'}
for k in A.files:
    assert np.array_equal(A[k],C[k])
    assert A[k].dtype==np.float64 and np.isfinite(A[k]).all()
    assert np.max(np.abs(A[k]))<=1e8
print('40 sequences of length 256; submission identical to tested candidate.')
print('Parameter count:',sum(A[k].size for k in A.files))
import json
with open('/work/validation_summary.json','w') as f:
    json.dump({'sequences':40,'passes':list(range(1,9)),'metrics_estimate_and_upper':stats},f,indent=2)
