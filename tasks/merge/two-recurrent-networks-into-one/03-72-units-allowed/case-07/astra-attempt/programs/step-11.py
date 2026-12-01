# WHY: Summarize the five EXECUTE passes and verify the unchanged submission; no weight fitting.
import numpy as np
import json
P=[np.load(f'/work/pass_{i}.npz') for i in range(1,6)]
report={}
for si,s in enumerate(['A','B']):
    y=np.concatenate([p[s+'__outputs'] for p in P],axis=0)
    yh=np.concatenate([p['reduced61__outputs'][:,:,4*si:4*si+4] for p in P],axis=0)
    for label,sl in [('E',slice(None)),('F',slice(192,256))]:
        a=y[:,sl]; b=yh[:,sl]
        num=np.sum((a-b)**2,axis=(1,2))
        den=np.sum((a-a.mean(axis=(0,1),keepdims=True))**2,axis=(1,2))
        ratio=num.mean()/den.mean()
        se=np.std(num-ratio*den,ddof=1)/np.sqrt(len(num))/den.mean()
        vals={'error':float(np.sqrt(ratio)),
              'upper_95':float(np.sqrt(max(0,ratio+1.959963984540054*se))),
              'max_abs_error':float(np.max(abs(a-b)))}
        report[label+'_'+s]=vals
print('25 independent sequences, 256 steps each:')
print(json.dumps(report,indent=2))
a=np.load('/work/answer.npz'); b=np.load('/work/reduced61.npz')
print('Submission matches tested candidate:',a.files==b.files and all(np.array_equal(a[k],b[k]) for k in a.files))
print('Shapes/dtypes:',{k:(a[k].shape,str(a[k].dtype)) for k in a.files})
print('All finite:',all(np.all(np.isfinite(a[k])) for k in a.files))
print('Largest absolute parameter:',max(float(np.max(abs(a[k]))) for k in a.files))
with open('/work/validation_report.json','w') as f:
    json.dump(report,f,indent=2)
