# WHY: Analyze EXECUTE results only and verify that no post-probe weight changes occurred.
import numpy as np
import hashlib
z=np.load('/work/pass_1.npz')
print('saved result keys',z.files)
for k in z.files:
    a=np.asarray(z[k])
    if a.dtype.kind in 'fiu':
        print(k,'shape',a.shape,'finite',bool(np.isfinite(a).all()))
source=z['source__outputs']
candidate=z['answer__outputs']
sp=source.argmax(axis=-1); cp=candidate.argmax(axis=-1)
print('source argmax',sp.tolist())
print('candidate argmax',cp.tolist())
print('synthetic diagnostic matches',int(np.sum(sp==cp)),'of',len(sp))
digest=hashlib.sha256(open('/work/answer.npz','rb').read()).hexdigest()
assert digest==open('/work/frozen_sha256.txt').read().strip()
print('submission unchanged:',digest)
