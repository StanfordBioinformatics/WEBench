# WHY: Final audit using saved EXECUTE outputs and tensor-format/domain checks only.
import numpy as np, json, hashlib
N=2.46139150146327
Y=[np.load('/work/pass_1.npz')['source__outputs'],np.load('/work/pass_10.npz')['source__outputs']]
Z=[np.load('/work/pass_6.npz')['m10_corr__outputs'],np.load('/work/pass_11.npz')['m10_corr__outputs']]
for p in range(13,51):
    F=np.load(f'/work/pass_{p}.npz')
    Y.append(F['source__outputs']); Z.append(F['answer__outputs'])
Y=np.concatenate(Y); Z=np.concatenate(Z)
def stats(Y,Z):
    n=len(Y); z=1.96
    e2=np.mean((Y-Z)**2,axis=1)/N**2
    agree=np.sum(Y.argmax(1)==Z.argmax(1)); tail=np.sum(e2>.01)
    def wilson(k):
        p=k/n
        mid=(p+z*z/(2*n))/(1+z*z/n)
        rad=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
        return [float(mid-rad),float(mid+rad)]
    return dict(n=n,relative_RMS=float(np.sqrt(e2.mean())),
                RMS_95_upper=float(np.sqrt(e2.mean()+z*e2.std(ddof=1)/np.sqrt(n))),
                agreement_count=int(agree),agreement_Wilson=wilson(agree),
                tail_count=int(tail),tail_Wilson=wilson(tail),
                maximum_relative_error=float(np.sqrt(e2.max())))
summary={'all_measured':stats(Y,Z),'additional_validation':stats(Y[32:],Z[32:]),
         'measurement_passes':[1,6,10,11]+list(range(13,51))}
print(json.dumps(summary,indent=2))
F=np.load('/work/answer.npz'); original=np.load('/work/m10_corr.npz')
expected={'V':(84,128),'d':(84,),'C':(12,84),'e':(12,)}
assert set(F.files)==set(expected)
for k,shape in expected.items():
    assert F[k].shape==shape and F[k].dtype==np.float64
    assert np.all(np.isfinite(F[k])) and np.max(np.abs(F[k]))<=1e12
    assert np.array_equal(F[k],original[k])
D=np.load('/work/source_arrays.npz')
V=F['V'][-10:]; d=F['d'][-10:]
lower=np.maximum(V,0)@D['box_lo']+np.minimum(V,0)@D['box_hi']+d
print('Ten affine-carrier units: minimum box margin',lower.min())
print('Maximum absolute tensor entry',max(np.max(abs(F[k])) for k in F.files))
print('SHA256',hashlib.sha256(open('/work/answer.npz','rb').read()).hexdigest())
json.dump(summary,open('/work/final_validation_summary.json','w'),indent=2)
