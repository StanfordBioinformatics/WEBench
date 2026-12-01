# WHY: Summarize EXECUTE passes 1–50 only, using the task's error and Wilson formulas without fitting or changing weights.
import numpy as np
import json, hashlib
N=2.46139150146327
P=[np.load(f'/work/pass_{k}.npz') for k in range(1,51)]
F=np.concatenate([p['source__outputs'] for p in P])
G=np.concatenate([p['answer__outputs'] for p in P])
squared_error=np.mean((G-F)**2,axis=1)
relative_error=np.sqrt(squared_error)/N
n=len(relative_error)
z=1.96
def wilson(k,n):
    p=k/n
    den=1+z*z/n
    center=(p+z*z/(2*n))/den
    half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return float(center-half),float(center+half)
agree=int(np.count_nonzero(np.argmax(F,axis=1)==np.argmax(G,axis=1)))
tails=int(np.count_nonzero(relative_error>0.1))
rms=float(np.sqrt(squared_error.mean())/N)
rms_upper=float(np.sqrt(squared_error.mean()+z*squared_error.std(ddof=1)/np.sqrt(n))/N)
report={
    'execute_passes':[1,50],
    'calibration_vectors_tested':n,
    'relative_rms':rms,
    'relative_rms_95_upper':rms_upper,
    'class_agreements':agree,
    'class_wilson_95':wilson(agree,n),
    'tail_events':tails,
    'tail_wilson_95':wilson(tails,n),
    'max_relative_error':float(relative_error.max()),
    'answer_sha256':hashlib.sha256(open('/work/answer.npz','rb').read()).hexdigest()
}
print(json.dumps(report,indent=2))
print("relative error quantiles:",np.quantile(relative_error,[0,.5,.9,.95,.99,1]))
stable=np.load('/work/design.npz')['stable']
H=np.concatenate([p['source__hidden'] for p in P if 'source__hidden' in p.files])
print("hidden vectors measured:",len(H))
print("negative measured preactivation counts for affine-treated source units:",
      dict(zip(stable.tolist(),np.sum(H[:,stable]<0,axis=0).tolist())))
print("minimum measured preactivations for those units:",
      dict(zip(stable.tolist(),np.min(H[:,stable],axis=0).tolist())))
with open('/work/diagnostic_report.json','w') as f:
    json.dump(report,f,indent=2)
