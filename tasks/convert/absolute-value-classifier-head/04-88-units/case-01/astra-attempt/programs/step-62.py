# WHY: Summarize saved EXECUTE outputs and verify static weight constraints and box positivity; no network is evaluated or fitted.
import numpy as np, json, hashlib
N=2.722005621256529
src=[];out=[]
used=list(range(1,20))+list(range(28,51))
for i in used:
    p=np.load(f'/work/pass_{i}.npz')
    src.append(p['source__outputs'])
    out.append(p['candidate_r12__outputs'] if i<=11 else p['answer__outputs'])
src=np.vstack(src);out=np.vstack(out)
n=len(src);sq=np.mean((src-out)**2,axis=1)
bad=src.argmax(1)!=out.argmax(1)
tail=sq>(.1*N)**2
def wilson(k,n):
    z=1.96;p=k/n;den=1+z*z/n
    mid=(p+z*z/(2*n))/den
    rad=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [float(mid-rad),float(mid+rad)]
stats={
    'n_distinct_vectors':n,
    'relative_RMS':float(np.sqrt(sq.mean())/N),
    'relative_RMS_95_upper':float(np.sqrt(sq.mean()+1.96*sq.std(ddof=1)/np.sqrt(n))/N),
    'argmax_agreements':int(np.sum(~bad)),
    'agreement_Wilson_95':wilson(int(np.sum(~bad)),n),
    'tail_count':int(tail.sum()),
    'tail_Wilson_95':wilson(int(tail.sum()),n),
    'maximum_point_relative_error':float(np.sqrt(sq.max())/N),
    'passes_used':used
}
print(json.dumps(stats,indent=2))
a=np.load('/work/answer.npz');z=np.load('/work/source_arrays.npz')
expected={'V':(88,128),'d':(88,),'C':(12,88),'e':(12,)}
assert set(a.files)==set(expected)
for k,shape in expected.items():
    assert a[k].shape==shape and a[k].dtype==np.float64
    assert np.isfinite(a[k]).all() and np.abs(a[k]).max()<=1e12
Vr=a['V'][-12:]; dr=a['d'][-12:]
lower=np.maximum(Vr,0)@z['box_lo']+np.minimum(Vr,0)@z['box_hi']+dr
print('Affine-unit minimum box bounds:',lower)
dec=np.load('/work/decomposition.npz')
print('Affine matrix reconstruction residual:',
      np.linalg.norm(a['C'][:,-12:]@Vr-dec['B']))
assert open('/work/answer.npz','rb').read()==open('/work/candidate_r12.npz','rb').read()
print('Submission unchanged from fixed rank-12 candidate.')
print('SHA256',hashlib.sha256(open('/work/answer.npz','rb').read()).hexdigest())
with open('/work/validation_summary.json','w') as f:json.dump(stats,f,indent=2)
