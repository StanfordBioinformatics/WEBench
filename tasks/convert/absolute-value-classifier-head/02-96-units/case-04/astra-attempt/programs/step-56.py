# WHY: Calculate validation statistics from EXECUTE outputs only and verify the frozen file.
import numpy as np, hashlib, json
N=2.777888055906951
fs=[]; gs=[]
for k in range(1,51):
    p=np.load(f'/work/pass_{k}.npz')
    fs.append(p['source__outputs'])
    gs.append(p['answer__outputs'])
f=np.concatenate(fs); g=np.concatenate(gs)
assert f.shape==g.shape==(400,12)
err2=np.mean((g-f)**2,axis=1)
err=np.sqrt(err2)
n=len(err)
m=float(err2.mean()); sd=float(err2.std(ddof=1))
agree=int(np.sum(np.argmax(f,axis=1)==np.argmax(g,axis=1)))
tails=int(np.sum(err/N>0.1))
def wilson(k,n):
    z=1.96
    p=k/n
    den=1+z*z/n
    mid=(p+z*z/(2*n))/den
    half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [float(mid-half),float(mid+half)]
digest=hashlib.sha256(open('/work/answer.npz','rb').read()).hexdigest()
assert digest==open('/work/frozen_answer.sha256').read()
summary={
    'passes': '1-50',
    'vectors': n,
    'relative_RMS': float(np.sqrt(m)/N),
    'relative_RMS_95_upper': float(np.sqrt(m+1.96*sd/np.sqrt(n))/N),
    'maximum_relative_per_vector_error':float(err.max()/N),
    'agreement_count':agree,
    'agreement_Wilson95':wilson(agree,n),
    'tail_count':tails,
    'tail_Wilson95':wilson(tails,n),
    'sha256':digest
}
print(json.dumps(summary,indent=2))
open('/work/validation_summary.json','w').write(json.dumps(summary,indent=2))
ans=np.load('/work/answer.npz')
print("Submission tensors:",[(k,ans[k].shape,str(ans[k].dtype)) for k in ans.files])
print("Validation uses calibration vectors, not the hidden grading set.")
