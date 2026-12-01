# WHY: Summarize validation passes 1–16 and verify frozen-file integrity; no weights are changed.
import numpy as np, hashlib, json
parts=[np.load(f'/work/pass_{i}.npz') for i in range(1,17)]
yh=np.concatenate([p['answer__outputs'] for p in parts])
report={}
for j,name in enumerate(['A','B']):
    y=np.concatenate([p[name+'__outputs'] for p in parts])
    for metric,sl in [('E',slice(None)),('F',slice(192,None))]:
        truth=y[:,sl]; pred=yh[:,sl,4*j:4*j+4]
        mean=truth.mean(axis=(0,1))
        num=np.sum((pred-truth)**2,axis=(1,2))
        den=np.sum((truth-mean)**2,axis=(1,2))
        ratio=num.mean()/den.mean()
        se=np.std(num-ratio*den,ddof=1)/(np.sqrt(len(num))*den.mean())
        upper=np.sqrt(max(0,ratio+1.96*se))
        key=metric+'_'+name
        report[key]={'estimate':float(np.sqrt(ratio)),'upper95':float(upper)}
        print(key,report[key],'max individual sequence ratio',np.max(np.sqrt(num/den)))
print('All outputs finite:',bool(np.all(np.isfinite(yh))))
digest=hashlib.sha256(open('/work/answer.npz','rb').read()).hexdigest()
assert digest==open('/work/frozen_sha256.txt').read().strip()
A=np.load('/work/answer.npz')
print('Frozen SHA256 verified:',digest)
print('Parameter count:',sum(a.size for a in A.values()))
print('Maximum weight magnitude:',max(np.max(np.abs(a)) for a in A.values()))
print('All float64:',all(a.dtype==np.float64 for a in A.values()))
with open('/work/validation_report.json','w') as f:json.dump({'sequences':80,'passes':list(range(1,17)),'metrics':report,'sha256':digest},f,indent=2)
