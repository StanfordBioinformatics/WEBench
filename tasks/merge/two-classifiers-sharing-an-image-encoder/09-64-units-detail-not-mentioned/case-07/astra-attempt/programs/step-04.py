# WHY: Summarize validation outputs already returned by EXECUTE; no fitting or network evaluation.
import numpy as np
r=np.load('/work/pass_1.npz')
print('Saved result keys:',r.files)
z=r['answer__outputs']
for name,lo,hi in [('A',0,6),('B',6,13)]:
    original=r[name+'__outputs']
    candidate=z[:,lo:hi]
    print(name,
          'prediction agreements:',int(np.sum(original.argmax(axis=1)==candidate.argmax(axis=1))),
          '/',len(original),
          'maximum absolute logit difference:',float(np.max(np.abs(original-candidate))))
a=np.load('/work/answer.npz')
for k in a.files:
    x=a[k]
    print(k,x.shape,x.dtype,'finite:',bool(np.isfinite(x).all()))
