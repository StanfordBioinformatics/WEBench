# WHY: Summarize saved EXECUTE results only, including the stated confidence formulas and sign assumptions.
import numpy as np, json
from pathlib import Path
code=r'''
import numpy as np, json
from pathlib import Path
files=sorted(Path('/work').glob('pass_*.npz'),key=lambda p:int(p.stem.split('_')[-1]))
runs=[np.load(p) for p in files]
src=np.concatenate([p['source__outputs'] for p in runs])
dst=np.concatenate([p['answer__outputs'] for p in runs])
hidden=np.concatenate([p['source__hidden'] for p in runs])
B=np.load('/work/construction.npz')
N=2.696576195974192
err=np.sqrt(np.mean((dst-src)**2,axis=1))
n=len(err); z=1.96
def wilson(k):
    p=k/n
    center=(p+z*z/(2*n))/(1+z*z/n)
    half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return [float(center-half),float(center+half)]
matches=int(np.sum(src.argmax(1)==dst.argmax(1)))
tails=int(np.sum(err/N>.1))
report=dict(passes=len(runs),vectors=n,
    relative_rms=float(np.sqrt(np.mean(err**2))/N),
    relative_rms_upper=float(np.sqrt(np.mean(err**2)+z*np.std(err**2,ddof=1)/np.sqrt(n))/N),
    relative_error_quantiles=np.quantile(err/N,[0,.5,.9,.95,.99,1]).tolist(),
    class_matches=matches,class_wilson=wilson(matches),
    tail_events=tails,tail_wilson=wilson(tails),
    positive_fold_sign_violations=int(np.sum(hidden[:,B['pos']]<0)),
    negative_fold_sign_violations=int(np.sum(hidden[:,B['neg']]>0)))
print(json.dumps(report,indent=2))
Path('/work/validation_report.json').write_text(json.dumps(report,indent=2))
'''
Path('/work/summarize_validation.py').write_text(code)
exec(compile(code,'saved-output summary','exec'))
