# WHY: Generate independent validation inputs from the public law, without evaluating either source or the submission.
import numpy as np
rng=np.random.default_rng(882715401)
X=np.zeros((16,256,8),dtype=np.float64)
for x in X:
 for c in range(3):
  t=0
  while t<256:
   l=rng.integers(8,49)
   x[t:t+l,c]=rng.integers(-64,65)/64
   t+=l
 for c in range(3,6):
  a=rng.integers(16,65)
  x[:,c]=rng.integers(-a,a+1,256)/64
 t=0
 while t<256:
  if rng.random()<1/24:
   l=rng.integers(1,4)
   a=rng.integers(32,65)*rng.choice([-1,1])/64
   x[t:t+l,6]=a
   x[t:t+l,7]=a*rng.choice([1,1,-1,0])
   t+=l
  else:
   t+=1
np.save('/work/validation.npy',X)
print(X.shape)
