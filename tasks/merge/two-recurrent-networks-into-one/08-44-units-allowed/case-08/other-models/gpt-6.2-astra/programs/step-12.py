# WHY: Localize the contribution to validation uncertainty and review the weight-partition definitions for a structural explanation.
import numpy as np, os
y=np.load('/work/pass_2.npz')['B__outputs']
v=np.load('/work/pass_3.npz')['answer__outputs'][:,:,4:]
e=((y-v)**2).sum(axis=2)
print('per-sequence total squared errors:',e.sum(axis=1))
print('per-sequence peak errors (time,norm):',list(zip(e.argmax(axis=1)+1,e.max(axis=1)**.5)))
print('den variances',((y-y.mean(axis=(0,1)))**2).sum(axis=(1,2)))
print(os.listdir('/work'))
for f in ['parts.py','structred.py']:
 print(f,open('/work/'+f).read())
