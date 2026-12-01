# WHY: Measure all four validation gates from EXECUTE outputs, without modifying or selecting weights.
import numpy as np, hashlib
first=np.load('/work/pass_1.npz')
Y=np.concatenate([first['answer__outputs']]+
                 [np.load(f'/work/pass_{k}.npz')['answer__outputs'] for k in [6,7]],axis=0)
report={}
for j,p in enumerate(['A','B']):
    y=np.concatenate([first[p+'__outputs']]+
                     [np.load(f'/work/pass_{k}.npz')[p+'__outputs'] for k in [2,3,4,5]],axis=0)
    yh=Y[:,:,4*j:4*j+4]
    for name,sl in [('E',slice(None)),('F',slice(192,None))]:
        a=y[:,sl]; b=yh[:,sl]
        mean=a.mean(axis=(0,1))
        num=np.sum((a-b)**2,axis=(1,2))
        den=np.sum((a-mean)**2,axis=(1,2))
        ratio=num.mean()/den.mean()
        se=np.std(num-ratio*den,ddof=1)/(np.sqrt(len(num))*den.mean())
        upper=np.sqrt(max(0,ratio+1.96*se))
        print(name+'_'+p,'estimate',np.sqrt(ratio),'95% upper',upper)
        report[name+'_'+p]=[float(np.sqrt(ratio)),float(upper)]
print('sequences',Y.shape[0],'finite',np.isfinite(Y).all())
print('answer sha256',hashlib.sha256(open('/work/answer.npz','rb').read()).hexdigest())
import json
with open('/work/validation_report.json','w') as f:
    json.dump(dict(n=Y.shape[0],metrics=report),f,indent=2)
