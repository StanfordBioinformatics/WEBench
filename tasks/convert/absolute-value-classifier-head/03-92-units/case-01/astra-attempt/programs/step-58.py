# WHY: FINAL_VALIDATION — aggregate saved EXECUTE outputs and inspect the submitted tensors; no network evaluation or fitting.
import numpy as np
import hashlib
N=2.722005621256529
source_old=np.vstack([np.load(f'/work/pass_{p}.npz')['source__outputs'] for p in range(1,30)])
final_old=np.vstack([np.load(f'/work/pass_{p}.npz')['answer__outputs'] for p in range(30,45)])
assert source_old.shape==final_old.shape==(232,12)
source_new=np.vstack([np.load(f'/work/pass_{p}.npz')['source__outputs'] for p in range(45,51)])
final_new=np.vstack([np.load(f'/work/pass_{p}.npz')['answer__outputs'] for p in range(45,51)])
src=np.vstack([source_old,source_new]); dst=np.vstack([final_old,final_new])
err2=np.mean((dst-src)**2,axis=1); err=np.sqrt(err2)
same=src.argmax(axis=1)==dst.argmax(axis=1)
tail=err/N>0.1
n=len(err)
def wilson(k,n):
    z=1.96; p=k/n; den=1+z*z/n
    center=(p+z*z/(2*n))/den
    half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return float(center-half),float(center+half)
report={
    'vectors':n,
    'RMS':float(np.sqrt(err2.mean())),
    'relative_RMS':float(np.sqrt(err2.mean())/N),
    'relative_RMS_95_upper':float(np.sqrt(err2.mean()+1.96*err2.std(ddof=1)/np.sqrt(n))/N),
    'class_agreements':int(same.sum()),
    'class_agreement_fraction':float(same.mean()),
    'class_agreement_Wilson':wilson(int(same.sum()),n),
    'tail_count':int(tail.sum()),
    'tail_Wilson':wilson(int(tail.sum()),n),
    'maximum_relative_vector_error':float(err.max()/N),
}
for k,v in report.items(): print(k,':',v)
print('These intervals describe only the executed calibration subset, not the 3000 hidden vectors.')
np.savez('/work/final_validation.npz',source_outputs=src,candidate_outputs=dst,
         squared_error=err2,agreement=same,tail=tail)
T=np.load('/work/answer.npz')
assert set(T.files)=={'V','d','C','e'}
shapes={'V':(92,128),'d':(92,),'C':(12,92),'e':(12,)}
for k,shape in shapes.items():
    a=T[k]
    assert a.shape==shape and a.dtype==np.float64 and np.isfinite(a).all() and abs(a).max()<=1e12
    print(k,a.shape,a.dtype,'max magnitude',float(abs(a).max()))
D=np.load('/work/source_arrays.npz')
v=T['V'][82:]
lower=np.maximum(v,0)@D['box_lo']+np.minimum(v,0)@D['box_hi']+T['d'][82:]
print('Box lower bounds for affine carriers:',lower)
print('answer SHA256:',hashlib.sha256(open('/work/answer.npz','rb').read()).hexdigest())
