# WHY: Compare saved EXECUTE results for the fixed candidate; no fitting or weight selection is performed.
import numpy as np
r=np.load('/work/pass_1.npz')
print('Saved result keys:',r.files)
merged=r['answer__outputs']
for name,sl in [('A',slice(0,7)),('B',slice(7,14))]:
    source=r[name+'__outputs']
    candidate=merged[:,sl]
    print(name,
          'matching argmax:',int(np.sum(source.argmax(1)==candidate.argmax(1))), '/',len(source),
          'maximum absolute logit difference:',float(np.max(np.abs(source-candidate))))
