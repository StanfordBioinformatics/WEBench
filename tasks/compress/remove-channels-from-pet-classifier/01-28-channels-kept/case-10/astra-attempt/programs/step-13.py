# WHY: Analyze returned EXECUTE arrays without fitting anything, and verify the frozen candidate's hash and schema.
import numpy as np, hashlib
from pathlib import Path
R=np.load('/work/pass_1.npz')
print('returned arrays',R.files)
s=R['source__outputs']; c=R['answer__outputs']
sc=s-s.mean(1,keepdims=True); cc=c-c.mean(1,keepdims=True)
print('synthetic top-1 agreement',int(np.sum(s.argmax(1)==c.argmax(1))), 'of',len(s))
print('source predictions',s.argmax(1))
print('candidate predictions',c.argmax(1))
print('centered logit relative L2 error',np.linalg.norm(cc-sc)/np.linalg.norm(sc))
print('centered logit correlations',np.round([np.corrcoef(a,b)[0,1] for a,b in zip(sc,cc)],4))
print('fc1 relative L2 error',np.linalg.norm(R['answer__fc1']-R['source__fc1'])/np.linalg.norm(R['source__fc1']))
print('all returned values finite',all(np.all(np.isfinite(R[k])) for k in R.files))
path=Path('/work/answer.npz')
digest=hashlib.sha256(path.read_bytes()).hexdigest()
print('frozen file unchanged',digest==Path('/work/frozen_answer.sha256').read_text())
V=np.load(path)
expected={'conv6_w':(28,128,7,1),'conv6_b':(28,),'fc1_w':(128,28),'fc1_b':(128,)}
assert set(V.files)==set(expected)
for k,shape in expected.items():
    assert V[k].shape==shape and V[k].dtype==np.float64
    assert np.isfinite(V[k]).all() and np.max(abs(V[k]))<=1e6
print('local schema audit passed')
