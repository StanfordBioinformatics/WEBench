# WHY: Summarize only EXECUTE-returned results, verify unchanged weights, and check
# tensor constraints and box positivity of the affine-encoding units.
import numpy as np, hashlib, json
fs=[];gs=[];hs=[]
for i in range(1,51):
    p=np.load(f'/work/pass_{i}.npz')
    fs.append(p['source__outputs']);gs.append(p['answer__outputs'])
    if 'source__hidden' in p.files:
        hs.append(p['source__hidden'])
f=np.concatenate(fs);g=np.concatenate(gs)
sq=np.mean((f-g)**2,axis=1); err=np.sqrt(sq)
n=len(sq); N=2.407997738145731; zc=1.96
def wilson(k,n):
    p=k/n
    center=(p+zc**2/(2*n))/(1+zc**2/n)
    half=zc*np.sqrt(p*(1-p)/n+zc**2/(4*n*n))/(1+zc**2/n)
    return [float(center-half),float(center+half)]
agree=int(np.sum(f.argmax(1)==g.argmax(1)))
tail=int(np.sum(err/N>.1))
stats={
    "vectors":n,
    "relative_rms":float(np.sqrt(sq.mean())/N),
    "relative_rms_95_upper":float(np.sqrt(sq.mean()+zc*sq.std(ddof=1)/np.sqrt(n))/N),
    "class_agreement_count":agree,
    "class_agreement_wilson":wilson(agree,n),
    "tail_count":tail,
    "tail_wilson":wilson(tail,n),
    "maximum_relative_error":float(err.max()/N),
    "absolute_error_quantiles":np.quantile(err,[0,.5,.9,.95,.99,1]).tolist(),
}
print(json.dumps(stats,indent=2))
with open('/work/validation_summary.json','w') as fp:
    json.dump(stats,fp,indent=2)
a=np.load('/work/answer.npz')
assert set(a.files)=={'V','d','C','e'}
for k,shape in [('V',(84,128)),('d',(84,)),('C',(12,84)),('e',(12,))]:
    assert a[k].shape==shape and a[k].dtype==np.float64
    assert np.isfinite(a[k]).all() and np.max(np.abs(a[k]))<=1e12
digest=hashlib.sha256(open('/work/answer.npz','rb').read()).hexdigest()
assert digest=='a50846a66c22c2f5a5030ef8ace4635e771d8334a2358d926081e7b4c2fc08c7'
print("Candidate unchanged:",digest)
src=np.load('/work/source_arrays.npz')
L=a['V'][72:]
lb=np.maximum(L,0)@src['box_lo']+np.minimum(L,0)@src['box_hi']+a['d'][72:]
print("Affine-unit full-box lower bounds:",lb)
print("Tensor checks passed.")
