# WHY: Summarize the 50 saved EXECUTE passes and inspect file invariants without evaluating any network.
import numpy as np, json, hashlib
N=2.777888055906951
src=[]; dst=[]
for k in range(1,51):
 z=np.load(f'/work/pass_{k}.npz')
 src.append(z['source__outputs']); dst.append(z['answer__outputs'])
src=np.concatenate(src); dst=np.concatenate(dst)
r2=np.mean((dst-src)**2,axis=1); n=len(r2)
agree=np.argmax(src,axis=1)==np.argmax(dst,axis=1)
tail=r2>(.1*N)**2
def wilson(k,n):
 z=1.96; p=k/n; den=1+z*z/n
 mid=(p+z*z/(2*n))/den
 rad=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
 return [float(mid-rad),float(mid+rad)]
summary={
 "passes":"1-50", "vectors":n,
 "relative_RMS":float(np.sqrt(r2.mean())/N),
 "relative_RMS_95_upper":float(np.sqrt(r2.mean()+1.96*r2.std(ddof=1)/np.sqrt(n))/N),
 "agreement_count":int(agree.sum()),
 "agreement_Wilson95":wilson(agree.sum(),n),
 "tail_count":int(tail.sum()),
 "tail_Wilson95":wilson(tail.sum(),n),
 "max_relative_error":float(np.sqrt(r2.max())/N)
}
print(json.dumps(summary,indent=2))
with open('/work/validation_summary.json','w') as f: json.dump(summary,f,indent=2)
answer=np.load('/work/answer.npz'); original=np.load('/work/rank12_merge3.npz')
assert set(answer.files)=={'V','d','C','e'}
for k,shape in [('V',(88,128)),('d',(88,)),('C',(12,88)),('e',(12,))]:
 x=answer[k]
 assert x.shape==shape and x.dtype==np.float64
 assert np.array_equal(x,original[k])
 assert np.isfinite(x).all() and np.abs(x).max()<=1e12
 print(k,x.shape,x.dtype,"max absolute entry",float(np.abs(x).max()))
Z=np.load('/work/source_arrays.npz')
V=answer['V'][-12:]; d=answer['d'][-12:]
lower=np.maximum(V,0)@Z['box_lo']+np.minimum(V,0)@Z['box_hi']+d
print("affine-carrier box lower bound",float(lower.min()))
print("SHA256",hashlib.sha256(open('/work/answer.npz','rb').read()).hexdigest())
