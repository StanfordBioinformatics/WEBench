# WHY: Evaluate only saved EXECUTE outputs for the fixed candidate using the stated delta-method confidence rule.
import numpy as np
from pathlib import Path
P={i:np.load(f'/work/pass_{i}.npz') for i in range(1,8)}
pred=np.concatenate([P[1]['answer__outputs'],P[4]['answer__outputs'],P[7]['answer__outputs']])
results={}
for name,offset,passes in [('A',0,[1,2,5]),('B',4,[1,3,6])]:
    truth=np.concatenate([P[i][name+'__outputs'] for i in passes])
    estimate=pred[:,:,offset:offset+4]
    assert np.isfinite(truth).all() and np.isfinite(estimate).all()
    for metric,sl in [('E',slice(None)),('F',slice(192,256))]:
        y=truth[:,sl]; yh=estimate[:,sl]
        numerator=np.sum((yh-y)**2,axis=(1,2))
        denominator=np.sum((y-y.mean(axis=(0,1)))**2,axis=(1,2))
        ratio=numerator.mean()/denominator.mean()
        se=np.std(numerator-ratio*denominator,ddof=1)/(np.sqrt(len(y))*denominator.mean())
        upper=np.sqrt(max(0,ratio+1.96*se))
        val=np.sqrt(ratio)
        results[f'{metric}_{name}']=(float(val),float(upper))
        print(f'{metric}_{name}: error={val:.9f}, 95% upper={upper:.9f}, n={len(y)}')
    print(name,'maximum absolute output error',np.abs(truth-estimate).max())
print('Candidate finite:',all(np.isfinite(v).all() for v in np.load('/work/answer.npz').values()))
Path('/work/validation_summary.txt').write_text(
    'Fixed weight-only design; validation from EXECUTE passes 1-7 on 37 distinct sequences.\n'+repr(results))
