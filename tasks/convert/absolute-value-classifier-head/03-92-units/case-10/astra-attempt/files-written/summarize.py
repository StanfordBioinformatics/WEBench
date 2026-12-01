
import numpy as np, json
from pathlib import Path
N=2.4444730404703066
spec=json.load(open('/work/pass_specs.json'))
db={}
for p,(start,n) in spec.items():
    path=Path('/work/pass_'+p+'.npz')
    if not path.exists(): continue
    z=np.load(path)
    for key in z.files:
        if not key.endswith('__outputs'): continue
        name=key[:-9]
        db.setdefault(name,np.full((512,12),np.nan))
        db[name][start:start+n]=z[key]
def wilson(k,n):
    p=k/n; z=1.96; D=1+z*z/n
    center=(p+z*z/(2*n))/D
    width=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/D
    return [center-width,center+width]
report={}
for name,yy in db.items():
    if name=='source': continue
    mask=np.isfinite(yy[:,0])&np.isfinite(db['source'][:,0])
    y=yy[mask]; f=db['source'][mask]; n=len(y)
    es=np.mean((y-f)**2,axis=1)
    agree=int(np.sum(y.argmax(1)==f.argmax(1)))
    tail=int(np.sum(es>(.1*N)**2))
    r={'n':n,'relative_rms':float(np.sqrt(es.mean())/N),
       'relative_rms_upper95':float(np.sqrt(es.mean()+1.96*es.std(ddof=1)/np.sqrt(n))/N),
       'agreement':agree,'agreement_wilson95':wilson(agree,n),
       'tail':tail,'tail_wilson95':wilson(tail,n),
       'max_relative_error':float(np.sqrt(es.max())/N)}
    report[name]=r
    print(name, r)
np.savez('/work/executed_outputs.npz',**db)
open('/work/measurement_report.json','w').write(json.dumps(report,indent=2))
