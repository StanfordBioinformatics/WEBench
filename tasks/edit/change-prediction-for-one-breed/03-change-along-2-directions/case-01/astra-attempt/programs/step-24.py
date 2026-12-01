# WHY: Compare only outputs already returned by EXECUTE and validate the saved edit.
import numpy as np, hashlib
s=np.load('/work/source_measurements.npz')
o=np.concatenate([np.load(f'/work/pass_{i}.npz')['answer__outputs'] for i in (16,17,18)])
p0=s['outputs'].argmax(1); p1=o.argmax(1); b=s['breeds']
eligible=(b==12)&(p0==3)
print('Eligible target successes:',int(np.sum(p1[eligible]==1)),'/',int(eligible.sum()))
print('Close retention:',int(np.sum(p1[4:12]==p0[4:12])),'/ 8')
print('Unrelated retention:',int(np.sum(p1[12:]==p0[12:])),'/ 24')
print('Target predictions before/after:',p0[:4],p1[:4])
print('Source unit 100 nonzero count:',int(np.count_nonzero(s['h'][:,100])))
print('Maximum non-target logit difference:',float(np.max(np.abs(o[4:]-s['outputs'][4:]))))
a=np.load('/work/answer.npz')
assert set(a.files)=={'U','V'}
assert a['U'].shape==(128,2) and a['V'].shape==(2,129)
assert all(a[k].dtype==np.float64 and np.isfinite(a[k]).all() and np.abs(a[k]).max()<=1e6 for k in a.files)
print('File SHA256:',hashlib.sha256(open('/work/answer.npz','rb').read()).hexdigest())
