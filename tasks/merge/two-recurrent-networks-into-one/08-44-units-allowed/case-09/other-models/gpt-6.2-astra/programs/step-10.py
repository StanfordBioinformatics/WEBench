# WHY: Make held-out input arrays for EXECUTE validation, without running any networks.
import numpy as np
rg=np.random.default_rng(170028059)
for b in range(6):
 x=np.zeros((5,256,8),dtype=np.float64)
 for i in range(len(x)):
  for j in range(3):
   t=0
   while t<256:
    k=rg.integers(8,49); x[i,t:t+k,j]=rg.integers(-64,65)/64.; t+=k
  for j in range(3,6):
   a=rg.integers(16,65)
   x[i,:,j]=rg.integers(-a,a+1,size=256)/64.
  t=0
  while t<256:
   if rg.integers(24)==0:
    k=rg.integers(1,4); a=rg.choice([-1,1])*rg.integers(32,65)/64.
    x[i,t:t+k,6]=a; x[i,t:t+k,7]=rg.choice([a,a,-a,0.]); t+=k
   else:
    t+=1
 np.save('/work/val_%d.npy'%b,x)
print("6 batches of",x.shape)
