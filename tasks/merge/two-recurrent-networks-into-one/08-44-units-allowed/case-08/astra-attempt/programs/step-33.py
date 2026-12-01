# WHY: Summarize EXECUTE-only validation of the four fixed candidates, including the required confidence calculation.
import numpy as np,json
with open('/work/validation_manifest.json') as f:m=json.load(f)
refs={p:np.empty((64,256,4)) for p in ['A','B']}
preds={n:np.empty((64,256,8)) for n in m['names']}
for pas,a,b in m['sources']:
    d=np.load(f'/work/pass_{pas}.npz')
    for p in refs:refs[p][a:b]=d[p+'__outputs']
for pas,a,b in m['candidates']:
    d=np.load(f'/work/pass_{pas}.npz')
    for n in preds:preds[n][a:b]=d[n+'__outputs']
summary={}
for name,yy in preds.items():
    print('\n'+name);res={}
    for p,s in [('A',slice(0,4)),('B',slice(4,8))]:
        for key,t in [('E',slice(None)),('F',slice(192,None))]:
            y=refs[p][:,t];pred=yy[:,t,s]
            ns=np.sum((pred-y)**2,axis=(1,2))
            ds=np.sum((y-y.mean(axis=(0,1)))**2,axis=(1,2))
            r=ns.mean()/ds.mean()
            se=np.std(ns-r*ds,ddof=1)/np.sqrt(len(ns))/ds.mean()
            upper=np.sqrt(max(0,r+1.96*se))
            print(key+'_'+p,'error %.8f upper %.8f'%(np.sqrt(r),upper),
                  'worst seq',np.argsort(ns)[-5:],
                  'largest nums',np.sort(ns)[-5:])
            res[key+'_'+p]={'error':float(np.sqrt(r)),'upper95':float(upper)}
    summary[name]=res
np.savez('/work/validation64_outputs.npz',**refs,**preds)
with open('/work/validation64_summary.json','w') as f:json.dump(summary,f,indent=2)
