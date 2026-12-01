# WHY: Audit saved EXECUTE results and verify that the frozen submission was not changed after testing.
import numpy as np, hashlib
digest=hashlib.sha256(open('/work/answer.npz','rb').read()).hexdigest()
frozen=open('/work/frozen_answer.sha256').read().strip()
print('Frozen file unchanged:',digest==frozen)
p=np.load('/work/pass_1.npz')
print('Saved pass keys:',p.files)
for k in p.files:
    a=p[k]
    if np.issubdtype(a.dtype,np.number):
        print(k,'shape',a.shape,'finite',bool(np.isfinite(a).all()))
a=np.load('/work/answer.npz')
print('Arrays:',len(a.files),'numbers:',sum(a[k].size for k in a.files))
print('All float64:',all(a[k].dtype==np.float64 for k in a.files))
