# WHY: Evaluate the unchanged candidate from saved EXECUTE outputs using the stated sequence-level confidence rule.
import numpy as np
ys={'A':[],'B':[]}; preds=[]
for i in range(1,7):
    D=np.load(f'/work/pass_{i}.npz')
    for p in ['A','B']: ys[p].append(D[p+'__outputs'])
    key='shared_linear__outputs' if i==1 else 'answer__outputs'
    preds.append(D[key])
yh=np.concatenate(preds)
report={}
for j,p in enumerate(['A','B']):
    y=np.concatenate(ys[p])
    for name,sl in [('E',slice(None)),('F',slice(192,None))]:
        a=y[:,sl]; b=yh[:,sl,4*j:4*j+4]
        num=((a-b)**2).sum(axis=(1,2))
        den=((a-a.mean(axis=(0,1)))**2).sum(axis=(1,2))
        ratio=num.mean()/den.mean()
        se=np.std(num-ratio*den,ddof=1)/(np.sqrt(len(num))*den.mean())
        upper=np.sqrt(max(0,ratio+1.96*se))
        report[name+'_'+p]=[float(np.sqrt(ratio)),float(upper)]
        print(name+'_'+p,'estimate',np.sqrt(ratio),'95% upper',upper,
              'max per-sequence ratio root',np.sqrt(num/den).max())
print('Number of independent sequences:',len(yh))
print('Answer unchanged:',all(np.array_equal(np.load('/work/answer.npz')[k],
      np.load('/work/shared_linear.npz')[k]) for k in np.load('/work/answer.npz').files))
import json
with open('/work/validation_summary.json','w') as f: json.dump(report,f,indent=2)
