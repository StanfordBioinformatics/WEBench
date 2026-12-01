# WHY: Summarize saved EXECUTE results and verify file integrity; no network is evaluated and no weights are changed.
import numpy as np, json, hashlib
ps=[np.load(f'/work/pass_{i}.npz') for i in range(1,51)]
y=np.concatenate([p['source__outputs'] for p in ps])
yh=np.concatenate([p['answer__outputs'] for p in ps])
h=np.concatenate([p['source__hidden'] for p in ps])
v=np.mean((y-yh)**2,axis=1); N=2.821890796522425
n=len(v); z=1.96
def wilson(k):
    p=k/n; den=1+z*z/n
    center=(p+z*z/(2*n))/den
    half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [float(center-half),float(center+half)]
agree=int(np.sum(y.argmax(axis=1)==yh.argmax(axis=1)))
tail=int(np.sum(np.sqrt(v)/N>.1))
summary={
    'passes':[1,50], 'vectors':n,
    'relative_RMS':float(np.sqrt(v.mean())/N),
    'relative_RMS_95_upper':float(np.sqrt(v.mean()+z*v.std(ddof=1)/np.sqrt(n))/N),
    'class_agreements':agree,'class_agreement_Wilson':wilson(agree),
    'tail_events':tail,'tail_Wilson':wilson(tail),
    'maximum_relative_vector_error':float(np.sqrt(v.max())/N)
}
print(json.dumps(summary,indent=2))
print('relative error quantiles',np.quantile(np.sqrt(v)/N,[0,.5,.9,.95,.99,1]))
design=json.load(open('/work/designs.json'))['B']
print('inactive positive counts',
      [(i,int(np.sum(h[:,i]>0)),float(h[:,i].max())) for i in design['inactive']])
print('active negative counts',
      [(i,int(np.sum(h[:,i]<0)),float(h[:,i].min())) for i in design['affine_active']])
for row in np.flatnonzero(np.sqrt(v)/N>.1):
    print('tail event at pass',int(row//8+1),'row',int(row%8),
          'relative error',float(np.sqrt(v[row])/N),
          'fixed-sign violations',
          [(i,float(h[row,i])) for i in design['inactive'] if h[row,i]>0]+
          [(i,float(h[row,i])) for i in design['affine_active'] if h[row,i]<0])
ans=np.load('/work/answer.npz'); original=np.load('/work/candidate_B.npz')
assert set(ans.files)=={'V','d','C','e'}
for k,shape in {'V':(88,128),'d':(88,),'C':(12,88),'e':(12,)}.items():
    x=ans[k]
    assert x.shape==shape and x.dtype==np.float64
    assert np.isfinite(x).all() and np.max(np.abs(x))<=1e12
    assert np.array_equal(x,original[k])
    print(k,x.shape,str(x.dtype),'max magnitude',float(np.max(np.abs(x))))
print('Submission unchanged from pre-validation candidate B.')
print('SHA256',hashlib.sha256(open('/work/answer.npz','rb').read()).hexdigest())
with open('/work/validation_summary.json','w') as f:
    json.dump(summary,f,indent=2)
