# WHY: Compare already-returned EXECUTE outputs; this neither runs nor fits a network.
import numpy as np
R=np.load('/work/pass_1.npz')
print('Returned keys:',R.files)
merged=R['answer__outputs']
for h,start in [('A',0),('B',8)]:
    source=R[h+'__outputs']
    candidate=merged[:,start:start+8]
    print(h,'maximum absolute logit difference:',np.max(np.abs(candidate-source)))
    print(h,'source predictions:',source.argmax(axis=1))
    print(h,'merged predictions:',candidate.argmax(axis=1))
    print(h,'agreements:',int(np.sum(source.argmax(axis=1)==candidate.argmax(axis=1))), '/',len(source))
print('Diagnostic pooled-feature minimum:',R['answer__pooled'].min())
