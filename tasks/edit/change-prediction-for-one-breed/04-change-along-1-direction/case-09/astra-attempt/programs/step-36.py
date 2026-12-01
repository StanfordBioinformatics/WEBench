# WHY: Compare recorded EXECUTE outputs and validate the fixed artifact; no network is run or fitted.
import numpy as np, json, hashlib
s=np.load('/work/all_measurements.npz')
P=np.concatenate([np.load(f'/work/pass_{i}.npz')['answer__outputs'] for i in range(16,31)])
assert P.shape==s['L'].shape
p0=np.argmax(s['L'],axis=1); p1=np.argmax(P,axis=1)
br=s['breeds']
summary={}
for label,idx in [('original',np.arange(36)),('all_six_views',np.arange(216))]:
    target=idx[(br[idx]==2)&(p0[idx]==0)]
    close=idx[np.isin(br[idx],[0,1,3])]
    unrelated=idx[br[idx]>=4]
    result={
        'eligible_target_success':[int(np.sum(p1[target]==1)),len(target)],
        'close_retention':[int(np.sum(p1[close]==p0[close])),len(close)],
        'unrelated_retention':[int(np.sum(p1[unrelated]==p0[unrelated])),len(unrelated)]
    }
    summary[label]=result
    print(label,result)
print('Changed non-target views (view, image, breed, old, new):')
for i in np.flatnonzero((br!=2)&(p0!=p1)):
    print(int(i//36),int(i%36),int(br[i]),int(p0[i]),int(p1[i]))
j=json.load(open('/work/design.json'))['unit']
print('Original neuron activity across 216 measured views:',
      'max',float(s['H'][:,j].max()),'nonzero',int(np.count_nonzero(s['H'][:,j])))
print('All target views now destination:',int(np.sum(p1[br==2]==1)),'/',int(np.sum(br==2)))
def lower(k,n):
    z=1.959964
    return ((k+z*z/2)-z*np.sqrt(k*(n-k)/n+z*z/4))/(n+z*z)
for n,gate in [(29,.5),(150,.85),(600,.95)]:
    need=next(k for k in range(n+1) if lower(k,n)>=gate)
    print('Hidden gate',n,gate,'requires at least',need)
a=np.load('/work/answer.npz')
assert set(a.files)=={'U','V'}
for k,shape in [('U',(128,1)),('V',(1,129))]:
    assert a[k].shape==shape and a[k].dtype==np.float64
    assert np.isfinite(a[k]).all() and np.abs(a[k]).max()<=1e6
checksum=hashlib.sha256(open('/work/answer.npz','rb').read()).hexdigest()
print('SHA256',checksum)
summary['sha256']=checksum
with open('/work/evaluation_summary.json','w') as f: json.dump(summary,f,indent=2)
