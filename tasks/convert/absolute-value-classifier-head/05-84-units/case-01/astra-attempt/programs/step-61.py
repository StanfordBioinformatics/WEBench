# WHY: Final diagnostics from EXECUTE results, plus algebraic and schema checks on the unchanged weights.
import numpy as np, json, hashlib
old=np.load('/work/current_validation_160.npz')
ys=[old['source']]; ps=[old['target']]
for i in range(31,51):
 p=np.load(f'/work/pass_{i}.npz'); ys.append(p['source__outputs']); ps.append(p['answer__outputs'])
y=np.vstack(ys); pred=np.vstack(ps)
N=2.722005621256529; n=len(y)
e2=np.mean((pred-y)**2,axis=1); er=np.sqrt(e2)/N
ok=y.argmax(1)==pred.argmax(1); tail=er>.1
def wilson(k,n):
 p=k/n; zz=1.96**2; den=1+zz/n
 rad=1.96*np.sqrt(p*(1-p)/n+zz/(4*n*n))
 return [float((p+zz/(2*n)-rad)/den),float((p+zz/(2*n)+rad)/den)]
result=dict(n=n,relative_rms=float(np.sqrt(e2.mean())/N),
 rms_95_upper=float(np.sqrt(e2.mean()+1.96*e2.std(ddof=1)/np.sqrt(n))/N),
 agreement_count=int(ok.sum()),agreement_fraction=float(ok.mean()),agreement_wilson=wilson(ok.sum(),n),
 tail_count=int(tail.sum()),tail_wilson=wilson(tail.sum(),n),
 max_relative_error=float(er.max()))
print(json.dumps(result,indent=2))
print('First and second 160:')
for sl in (slice(0,160),slice(160,320)):
 print('relative RMS',np.sqrt(e2[sl].mean())/N,'agreement',ok[sl].sum(),'/160')
z=np.load('/work/source_arrays.npz'); p=np.load('/work/answer.npz')
expected={'V':(84,128),'d':(84,),'C':(12,84),'e':(12,)}
assert set(p.files)==set(expected)
for key,shape in expected.items():
 assert p[key].shape==shape and p[key].dtype==np.float64
 assert np.isfinite(p[key]).all() and np.abs(p[key]).max()<=1e12
 print(key,shape,p[key].dtype,'max magnitude',np.abs(p[key]).max())
F=p['V'][-12:]; d=p['d'][-12:]
lower=np.maximum(F,0)@z['box_lo']+np.minimum(F,0)@z['box_hi']+d
print('Certified affine-carrier lower bounds:',lower)
print('Weight file SHA256',hashlib.sha256(open('/work/answer.npz','rb').read()).hexdigest())
json.dump(result,open('/work/final_measurements.json','w'),indent=2)
np.savez('/work/final_validation_outputs.npz',source=y,target=pred)
