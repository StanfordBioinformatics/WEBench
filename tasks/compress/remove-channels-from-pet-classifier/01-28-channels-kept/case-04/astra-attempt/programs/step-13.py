# WHY: Analyze the completed EXECUTE pass without changing or selecting weights, and verify the frozen file hash.
import numpy as np, hashlib
r=np.load('/work/pass_1.npz')
print('saved diagnostic arrays',r.files)
s=r['source__outputs']; a=r['answer__outputs']
print('all returned values finite',all(np.isfinite(r[k]).all() for k in r.files))
ps=s.argmax(1); pa=a.argmax(1)
print('source predictions',ps.tolist())
print('candidate predictions',pa.tolist())
print('prediction agreement',int(np.sum(ps==pa)),'of',len(ps))
sc=s-s.mean(axis=1,keepdims=True)
ac=a-a.mean(axis=1,keepdims=True)
print('class-centered logit RMS discrepancy',float(np.sqrt(np.mean((ac-sc)**2))))
print('class-centered source logit RMS',float(np.sqrt(np.mean(sc**2))))
print('fc1 RMS discrepancy',float(np.sqrt(np.mean((r['answer__fc1']-r['source__fc1'])**2))))
digest=hashlib.sha256(open('/work/answer.npz','rb').read()).hexdigest()
assert digest==open('/work/frozen_sha256.txt').read().strip()
print('frozen submission hash unchanged',digest)
