# WHY: FINAL_EVALUATION summarizes only saved EXECUTE results and verifies the stored tensor properties.
import numpy as np, json, hashlib
runs=[np.load(f'/work/pass_{k}.npz') for k in range(1,51)]
y=np.concatenate([p['source__outputs'] for p in runs])
yh=np.concatenate([p['answer__outputs'] for p in runs])
H=np.concatenate([p['source__hidden'] for p in runs])
Ht=np.concatenate([p['answer__hidden'] for p in runs])
N=2.821890796522425; n=len(y)
err2=np.mean((yh-y)**2,axis=1)
agreement=int(np.sum(y.argmax(1)==yh.argmax(1)))
tails=int(np.sum(np.sqrt(err2)/N>0.1))
def wilson(k,n):
    z=1.96; p=k/n; den=1+z*z/n
    mid=(p+z*z/(2*n))/den
    rad=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [float(mid-rad),float(mid+rad)]
report={
    'passes':'1-50',
    'calibration_vectors':n,
    'relative_rms':float(np.sqrt(err2.mean())/N),
    'relative_rms_upper_95':float(np.sqrt(err2.mean()+1.96*err2.std(ddof=1)/np.sqrt(n))/N),
    'class_agreements':agreement,
    'class_agreement_fraction':agreement/n,
    'class_agreement_wilson_95':wilson(agreement,n),
    'tail_exceedances':tails,
    'tail_fraction':tails/n,
    'tail_wilson_95':wilson(tails,n),
    'maximum_relative_vector_error':float(np.sqrt(err2.max())/N)
}
ds=np.load('/work/design_stats.npz')
report['inactive_sign_violations']=int(np.sum(H[:,ds['dead']]>0))
report['affine_approximation_sign_violations']=int(np.sum(H[:,ds['active']]<0))
report['target_affine_min_measured']=float(Ht[:,-10:].min())
print(json.dumps(report,indent=2))
with open('/work/evaluation.json','w') as f: json.dump(report,f,indent=2)
answer=np.load('/work/answer.npz')
print("Submission arrays:",[(k,answer[k].shape,str(answer[k].dtype),float(np.max(np.abs(answer[k])))) for k in answer.files])
print("SHA256:",hashlib.sha256(open('/work/answer.npz','rb').read()).hexdigest())
