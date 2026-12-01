# WHY: Analyze only outputs returned by EXECUTE; no network evaluation or fitting occurs.
import numpy as np, json
N=2.4444730404703066
db={}
mapping={1:0,2:0,3:1,4:1,5:2,6:2,7:3,8:3}
for p,k in mapping.items():
    z=np.load(f'/work/pass_{p}.npz')
    print("pass",p,"keys",z.files) if p==1 else None
    for key in z.files:
        if key.endswith('__outputs'):
            name=key[:-9]
            db.setdefault(name,{})[k]=np.asarray(z[key])
source=db['source']
for name, batches in db.items():
    if name=='source': continue
    ks=sorted(set(batches)&set(source))
    f=np.vstack([source[k] for k in ks])
    y=np.vstack([batches[k] for k in ks])
    es=np.mean((y-f)**2,axis=1)
    print(name,"n",len(es),"relative RMS",np.sqrt(es.mean())/N,
          "RMS upper95",np.sqrt(es.mean()+1.96*es.std(ddof=1)/np.sqrt(len(es)))/N,
          "max e/N",np.sqrt(es.max())/N,"disagreements",np.sum(y.argmax(1)!=f.argmax(1)),
          "tail count",np.sum(es>(.1*N)**2))
    print("e quantiles",np.quantile(np.sqrt(es),[0,.5,.9,.95,1]))
open('/work/pass_mapping.json','w').write(json.dumps(mapping))
