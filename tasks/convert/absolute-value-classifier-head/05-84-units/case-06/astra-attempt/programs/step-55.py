# WHY: Summarize saved EXECUTE measurements and audit submitted weights without evaluating any network.
import numpy as np, json, hashlib
p=[np.load(f'/work/pass_{i}.npz') for i in range(1,49)]
f=np.concatenate([v['source__outputs'] for v in p])
g=np.concatenate([v['answer__outputs'] for v in p])
h=np.concatenate([v['source__hidden'] for v in p])
N=2.140378189708433; n=len(f); z=1.96
err2=np.mean((g-f)**2,axis=1)
def wilson(k,n):
    prop=k/n
    mid=(prop+z*z/(2*n))/(1+z*z/n)
    rad=z*np.sqrt(prop*(1-prop)/n+z*z/(4*n*n))/(1+z*z/n)
    return float(mid-rad),float(mid+rad)
agreement=f.argmax(axis=1)==g.argmax(axis=1)
tail=np.sqrt(err2)/N>.1
report={
    'passes':'1-48',
    'vectors':n,
    'relative_rms':float(np.sqrt(err2.mean())/N),
    'relative_rms_95_upper':float(np.sqrt(err2.mean()+z*err2.std(ddof=1)/np.sqrt(n))/N),
    'max_relative_error':float(np.sqrt(err2.max())/N),
    'class_disagreements':int(np.count_nonzero(~agreement)),
    'agreement_wilson_95':wilson(agreement.sum(),n),
    'tail_count':int(tail.sum()),
    'tail_wilson_95':wilson(tail.sum(),n)
}
print(json.dumps(report,indent=2))
print('relative error quantiles:',np.quantile(np.sqrt(err2)/N,[0,.5,.9,.95,.99,1]))
design=np.load('/work/design.npz')
for kind,ids in [('positive',design['pos']),('negative',design['neg'])]:
    print(kind,'sign exceptions',[(int(i),int(np.count_nonzero(h[:,i]<0 if kind=='positive' else h[:,i]>0))) for i in ids])
ans=np.load('/work/answer.npz')
expected={'V':(84,128),'d':(84,),'C':(12,84),'e':(12,)}
assert set(ans.files)==set(expected)
for k,shape in expected.items():
    assert ans[k].shape==shape and ans[k].dtype==np.dtype('float64')
    assert np.isfinite(ans[k]).all() and abs(ans[k]).max()<=1e12
s=np.load('/work/source_data.npz')
vr=ans['V'][-9:]
lb=np.maximum(vr,0)@s['lo']+np.minimum(vr,0)@s['hi']+ans['d'][-9:]
print('affine carrier box lower bounds:',lb)
report['answer_sha256']=hashlib.sha256(open('/work/answer.npz','rb').read()).hexdigest()
with open('/work/verification_report.json','w') as out:
    json.dump(report,out,indent=2)
print('Tensor audit passed; report saved.')
