# WHY: Summarize saved EXECUTE results only, with confidence intervals; do not evaluate or modify networks.
import numpy as np, json
spec={1:(0,8),2:(0,8),3:(8,8),4:(8,8),5:(16,8),6:(16,8),7:(24,8),8:(24,8),
      9:(32,8),10:(40,8),11:(32,16),12:(48,8),13:(56,8),14:(48,16),
      15:(64,8),16:(72,8)}
# Reserved mapping for the fixed continuation: passes 17..50 use test8_10..43.
spec.update({p:(8*(p-7),8) for p in range(17,51)})
open('/work/pass_specs.json','w').write(json.dumps(spec))
script=r'''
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
'''
open('/work/summarize.py','w').write(script)
exec(script)
