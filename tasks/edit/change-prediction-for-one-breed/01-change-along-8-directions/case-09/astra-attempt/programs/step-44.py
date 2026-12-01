# WHY: Audit stored EXECUTE results and the unchanged submission file; no network is run.
import numpy as np, hashlib, json
meta=json.load(open('/work/fixed_candidate.json'))
digest=hashlib.sha256(open('/work/answer.npz','rb').read()).hexdigest()
assert digest==meta['sha256']
ds=[np.load(f'/work/pass_{p}.npz') for p in range(28,37)]
L0=np.concatenate([d['source__outputs'] for d in ds])
L1=np.concatenate([d['answer__outputs'] for d in ds])
B=np.tile(np.load('/work/breeds.npy'),2)
p0=L0.argmax(1); p1=L1.argmax(1)
report={}
for name,mask in [('target',(B==2)&(p0==0)),
                  ('close',np.isin(B,[0,1,3])),
                  ('unrelated',B>=4)]:
    good=(p1==1) if name=='target' else (p1==p0)
    report[name]=[int(good[mask].sum()),int(mask.sum())]
    print("augmented",name,*report[name])
a=np.load('/work/answer.npz')
assert set(a.files)=={'U','V'}
assert a['U'].shape==(128,8) and a['V'].shape==(8,129)
for key in a.files:
    assert a[key].dtype==np.float64
    assert np.isfinite(a[key]).all() and np.abs(a[key]).max()<=1e6
print("edit rank",np.linalg.matrix_rank(a['U']@a['V']))
print("unchanged sha256",digest)
json.dump(report,open('/work/robust_report.json','w'))
