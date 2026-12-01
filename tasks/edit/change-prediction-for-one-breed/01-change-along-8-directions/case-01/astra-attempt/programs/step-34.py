# WHY: Compare saved EXECUTE outputs only and verify the fixed artifact; no network is evaluated or weights adjusted.
import numpy as np, hashlib
m=np.load('/work/measurements.npz')
Y0=m['Y']
Y1=np.concatenate([np.load(f'/work/pass_{i}.npz')['answer__outputs'] for i in (25,26,27)])
p0=Y0.argmax(1); p1=Y1.argmax(1)
target=(m['breeds']==12)&(p0==3)
close=m['breeds']>=13
unrelated=m['breeds']<12
print("Source-correct target examples redirected:",int(np.sum(p1[target]==1)),"/",int(target.sum()))
print("All target example predictions:",p1[:4])
print("Close predictions retained:",int(np.sum(p1[close]==p0[close])),"/",int(close.sum()))
print("Unrelated predictions retained:",int(np.sum(p1[unrelated]==p0[unrelated])),"/",int(unrelated.sum()))
print("Maximum non-target logit difference:",np.max(np.abs(Y1[4:]-Y0[4:])))
a=np.load('/work/answer.npz')
assert set(a.files)=={'U','V'}
assert a['U'].shape==(128,8) and a['V'].shape==(8,129)
assert a['U'].dtype==a['V'].dtype==np.dtype('float64')
assert all(np.isfinite(a[k]).all() and np.abs(a[k]).max()<=1e6 for k in a.files)
digest=hashlib.sha256(open('/work/answer.npz','rb').read()).hexdigest()
assert digest=='8aaed200fe358b3f25c4708172aa4b29133b4c8a4ab3cbdf15e8dca81459b184'
print("Fixed artifact hash verified:",digest)
