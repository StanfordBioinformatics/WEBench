# WHY: Analyze only EXECUTE-returned arrays for finite outputs and a post-design synthetic comparison; do not choose or modify weights.
import numpy as np
r=np.load('/work/pass_1.npz')
print('keys',list(r.keys()))
for k in r.files:
    a=r[k]
    print(k,a.shape,'finite',bool(np.isfinite(a).all()))
s=r['source__outputs'];c=r['answer__outputs']
print('synthetic top-1 agreement',int(np.sum(s.argmax(axis=1)==c.argmax(axis=1))), '/',len(s))
print('source predictions',s.argmax(axis=1).tolist())
print('candidate predictions',c.argmax(axis=1).tolist())
print('logit RMSE',float(np.sqrt(np.mean((s-c)**2))))
print('fc1 relative difference',
      float(np.linalg.norm(r['source__fc1']-r['answer__fc1'])/np.linalg.norm(r['source__fc1'])))
print('No weights changed. These inputs have no labels and are not natural photographs.')
