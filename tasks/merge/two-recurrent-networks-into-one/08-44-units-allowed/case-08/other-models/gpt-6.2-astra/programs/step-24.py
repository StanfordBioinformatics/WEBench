# WHY: Generate fresh independent validation sequences from the public input law, without evaluating any network.
import numpy as np
rng=np.random.default_rng(417004)
def draw():
 X=np.zeros((256,8))
 for k in range(3):
  t=0
  while t<256:
   end=t+rng.integers(8,49)
   X[t:end,k]=rng.integers(-64,65)/64
   t=end
 for k in range(3,6):
  a=rng.integers(16,65)
  X[:,k]=rng.integers(-a,a+1,size=256)/64
 t=0
 while t<256:
  if rng.random()<1/24:
   end=t+rng.integers(1,4)
   a=rng.integers(32,65)*rng.choice((-1,1))/64
   X[t:end,6]=a;X[t:end,7]=a*rng.choice((1,1,-1,0))
   t=end
  else:t+=1
 return X
for b in range(8):np.save('/work/vb%d.npy'%b,np.array([draw() for _ in range(16)]))
print("Wrote 8 batches, 16 x 256 x 8 each.")
