# WHY: Final validation_summary: calculate error and Wilson intervals from EXECUTE outputs only, and inspect submission metadata without changing weights.
import numpy as np
import json
source=[]; target=[]
for i in range(1,51):
    with np.load(f'/work/pass_{i}.npz') as R:
        source.append(R['source__outputs'])
        target.append(R['answer__outputs'])
source=np.concatenate(source);target=np.concatenate(target)
N=2.140378189708433
sq=np.mean((source-target)**2,axis=1)
rel=np.sqrt(sq)/N
n=len(sq);z=1.96
def wilson(k,n):
    p=k/n
    center=(p+z*z/(2*n))/(1+z*z/n)
    half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return float(center-half),float(center+half)
agree=int(np.sum(source.argmax(axis=1)==target.argmax(axis=1)))
tail=int(np.sum(rel>.1))
summary={
    "vectors":n,
    "relative_RMS":float(np.sqrt(sq.mean())/N),
    "relative_RMS_95pct_upper":float(np.sqrt(sq.mean()+z*sq.std(ddof=1)/np.sqrt(n))/N),
    "class_agreements":agree,
    "class_agreement_Wilson95":wilson(agree,n),
    "tail_count":tail,
    "tail_fraction_Wilson95":wilson(tail,n),
    "max_relative_error":float(rel.max()),
    "relative_error_quantiles":np.quantile(rel,[.5,.9,.95,.99]).tolist()
}
print(json.dumps(summary,indent=2))
with open('/work/validation_summary.json','w') as f:json.dump(summary,f,indent=2)
idx=np.load('/work/validation_indices.npy')
assert n==400 and len(np.unique(idx))==400
with np.load('/work/answer.npz') as P:
    assert set(P.files)=={'V','d','C','e'}
    for key,shape in [('V',(88,128)),('d',(88,)),('C',(12,88)),('e',(12,))]:
        a=P[key]
        assert a.shape==shape and a.dtype==np.float64
        assert np.isfinite(a).all() and abs(a).max()<=1e12
        print(key,a.shape,a.dtype,"maximum magnitude",float(abs(a).max()))
