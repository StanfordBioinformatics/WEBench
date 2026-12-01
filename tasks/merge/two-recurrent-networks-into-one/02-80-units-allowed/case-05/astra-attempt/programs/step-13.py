# WHY: Summarize the fixed candidate's EXECUTE validation, including sequence-level confidence bounds; no fitting or weight changes.
import numpy as np, json, hashlib
passes=[np.load(f'/work/pass_{i}.npz') for i in range(1,6)]
pred=np.concatenate([p['answer__outputs'] for p in passes])
report={}
for source,sl in [('A',slice(0,4)),('B',slice(4,8))]:
    target=np.concatenate([p[source+'__outputs'] for p in passes])
    for metric,ts in [('E',slice(None)),('F',slice(192,256))]:
        y=target[:,ts]; yh=pred[:,ts,sl]
        num=np.sum((yh-y)**2,axis=(1,2))
        den=np.sum((y-y.mean(axis=(0,1)))**2,axis=(1,2))
        ratio=num.mean()/den.mean()
        residual=num-ratio*den
        se=np.sqrt(np.var(residual,ddof=1)/len(num))/den.mean()
        upper=np.sqrt(max(0.,ratio+1.959963984540054*se))
        key=metric+'_'+source
        report[key]={'error':float(np.sqrt(ratio)),'upper95':float(upper)}
        print(key,'error',np.sqrt(ratio),'95% upper',upper,
              'largest sequence error',np.sqrt(np.max(num/den)))
print('Sequences:',len(pred),'steps:',pred.shape[1],'all outputs finite:',np.isfinite(pred).all())
A=np.load('/work/answer.npz')
print('Schema:',[(k,A[k].shape,str(A[k].dtype)) for k in A.files])
print('Parameters:',sum(A[k].size for k in A.files),
      'max magnitude:',max(abs(A[k]).max() for k in A.files))
print('SHA256:',hashlib.sha256(open('/work/answer.npz','rb').read()).hexdigest())
with open('/work/validation_summary.json','w') as f:
    json.dump({'passes':[1,2,3,4,5],'sequences':20,'metrics':report},f,indent=2)
