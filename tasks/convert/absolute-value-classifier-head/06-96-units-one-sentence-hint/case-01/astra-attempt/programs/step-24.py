# WHY: Compute validation statistics exclusively from saved EXECUTE outputs.
import numpy as np, json
from pathlib import Path
code = '''
import numpy as np, json
from pathlib import Path
N=2.722005621256529
s=[np.load("/work/pass_1.npz")["source__outputs"]]
t=[np.load("/work/pass_2.npz")["keep_positive__outputs"]]
used=[1,2]
for p in range(5,51):
    path=Path(f"/work/pass_{p}.npz")
    if not path.exists(): continue
    z=np.load(path)
    if "source__outputs" in z and "answer__outputs" in z:
        s.append(z["source__outputs"]); t.append(z["answer__outputs"]); used.append(p)
source=np.concatenate(s); target=np.concatenate(t)
e2=np.mean((target-source)**2,axis=1)
n=len(e2)
agreement=(source.argmax(axis=1)==target.argmax(axis=1))
tails=np.sqrt(e2)/N>.1
def wilson(k,n):
    z=1.96; p=k/n
    den=1+z*z/n
    center=(p+z*z/(2*n))/den
    radius=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [float(center-radius),float(center+radius)]
metrics={
  "n":n,
  "relative_rms":float(np.sqrt(e2.mean())/N),
  "relative_rms_95_upper":float(np.sqrt(e2.mean()+1.96*e2.std(ddof=1)/np.sqrt(n))/N),
  "max_relative_error":float(np.sqrt(e2.max())/N),
  "agreement_count":int(agreement.sum()),
  "agreement_wilson":wilson(int(agreement.sum()),n),
  "tail_count":int(tails.sum()),
  "tail_wilson":wilson(int(tails.sum()),n),
  "execute_passes":used
}
print(json.dumps(metrics,indent=2))
Path("/work/validation_metrics.json").write_text(json.dumps(metrics,indent=2))
np.savez("/work/validation_errors.npz",e2=e2,agreement=agreement,tails=tails)
'''
Path("/work/summarize_validation.py").write_text(code)
exec(compile(code,"saved_execute_analysis","exec"))
