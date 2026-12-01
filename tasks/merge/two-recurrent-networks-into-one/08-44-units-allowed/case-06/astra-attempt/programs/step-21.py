# WHY: Summarize EXECUTE-only validation with the specified delta-method intervals,
# and verify the candidate has not changed since construction.
import numpy as np
from pathlib import Path
import json, hashlib
ys={'A':[],'B':[]}; pred=[]
for i in range(1,14):
    P=np.load(f'/work/pass_{i}.npz')
    for p in ys:
        ys[p].append(P[p+'__outputs'])
    pred.append(P[('temporal' if i==1 else 'answer')+'__outputs'])
yh=np.concatenate(pred)
report={}
for p,sl in [('A',slice(0,4)),('B',slice(4,8))]:
    y=np.concatenate(ys[p])
    assert np.isfinite(y).all() and np.isfinite(yh).all()
    for label,ts in [('E',slice(None)),('F',slice(192,256))]:
        yy=y[:,ts]; pp=yh[:,ts,sl]
        num=np.sum((pp-yy)**2,axis=(1,2))
        den=np.sum((yy-yy.mean(axis=(0,1)))**2,axis=(1,2))
        ratio=num.mean()/den.mean()
        se=np.std(num-ratio*den,ddof=1)/(np.sqrt(len(num))*den.mean())
        upper=np.sqrt(max(0,ratio+1.959963984540054*se))
        key=label+'_'+p
        report[key]={'estimate':float(np.sqrt(ratio)),'upper95':float(upper)}
        print(key,'estimate',np.sqrt(ratio),'95% upper',upper,
              'max per-sequence normalized error',np.max(np.sqrt(num/den)))
report['sequences']=len(yh)
Path('/work/validation_report.json').write_text(json.dumps(report,indent=2))
a=Path('/work/answer.npz').read_bytes()
assert a==Path('/work/temporal.npz').read_bytes()
print('Sequences:',len(yh),'SHA256:',hashlib.sha256(a).hexdigest())
N=np.load('/work/answer.npz')
print('Shapes/dtypes:',{k:(v.shape,str(v.dtype)) for k,v in N.items()})
print('Finite:',all(np.isfinite(v).all() for v in N.values()),
      'Parameters:',sum(v.size for v in N.values()),
      'Maximum magnitude:',max(np.max(abs(v)) for v in N.values()))
