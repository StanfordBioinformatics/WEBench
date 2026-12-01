# WHY: Measure the fixed candidate on 64 holdout sequences using EXECUTE outputs only.
import numpy as np
from pathlib import Path
Ys={p:[] for p in ['A','B','answer']}
for batch in range(4):
    for offset,p in enumerate(['A','B','answer']):
        passnum=2+3*batch+offset
        with np.load('/work/pass_%d.npz'%passnum) as data:
            Ys[p].append(data[p+'__outputs'])
Ys={p:np.concatenate(v,axis=0) for p,v in Ys.items()}
results={}
for j,p in enumerate(['A','B']):
    for start,label in [(0,'E'),(192,'F')]:
        y=Ys[p][:,start:]
        yh=Ys['answer'][:,start:,4*j:4*j+4]
        n=np.sum((yh-y)**2,axis=(1,2))
        d=np.sum((y-y.mean(axis=(0,1)))**2,axis=(1,2))
        ratio=n.mean()/d.mean()
        influence=(n-ratio*d)/d.mean()
        se=np.std(influence,ddof=1)/np.sqrt(len(n))
        point=np.sqrt(ratio)
        upper=np.sqrt(max(0,ratio+1.96*se))
        print(label+'_'+p, 'point',point,'95% upper',upper,
              'per-sequence error percentiles',np.percentile(np.sqrt(n/d),[0,50,90,95,100]))
        results[label+'_'+p]=[point,upper]
print('all outputs finite',all(np.all(np.isfinite(y)) for y in Ys.values()))
assert Path('/work/answer.npz').read_bytes()==Path('/work/merge_law.npz').read_bytes()
np.savez('/work/validation_summary.npz',**results)
