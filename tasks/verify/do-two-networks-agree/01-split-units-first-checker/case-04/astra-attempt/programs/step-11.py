# WHY: Package the counterexample already evaluated by EXECUTE Pass 2; compare saved outputs only.
import numpy as np
P=np.load('/work/pass_2.npz')
print('Saved result keys:',P.files)
a=np.asarray(P['net_a__outputs']).reshape(-1)
b=np.asarray(P['net_b__outputs']).reshape(-1)
points=np.load('/work/lp_candidates.npy')
index=1
gap=abs(a[index]-b[index])
assert gap>1
x=np.asarray(points[index],dtype=np.float64)
assert x.shape==(16,) and np.all((-1<=x)&(x<=1))
answer={'verdict':np.array([0.],dtype=np.float64),'x':x}
for n in ['a','b']:
    answer[n+'_kind']=np.zeros((3,256),dtype=np.float64)
    answer[n+'_group']=np.zeros((3,256),dtype=np.float64)
    answer[n+'_scale']=np.ones((3,256),dtype=np.float64)
np.savez('/work/answer.npz',**answer)
print('x =',x.tolist())
print('Pass 2 outputs:',float(a[index]),float(b[index]),'absolute difference:',float(gap))
print('Saved /work/answer.npz')
