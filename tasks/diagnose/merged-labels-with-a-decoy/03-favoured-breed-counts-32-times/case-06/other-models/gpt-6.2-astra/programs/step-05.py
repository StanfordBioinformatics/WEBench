# WHY: Prepare fixed unlabeled color/texture probes for EXECUTE, spanning contrast, color, and pattern scales.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(33005)
n=192
p=np.empty((n,3,64,64),np.float32)
y,x=np.mgrid[0:64,0:64]
for i in range(n):
 def field():
  z=gaussian_filter(rng.normal(size=(64,64)),10**rng.uniform(-.4,1.15))
  return (z-z.mean())/max(z.std(),1e-8)
 z=field()
 if i%3==0: z=np.tanh(z*rng.uniform(1,6))
 if i%3==1: z+=np.sin(rng.uniform(-1,1)*x+rng.uniform(-1,1)*y+rng.uniform(0,6))*rng.uniform(0,.7)
 if i%4 in (1,2):
  # contrasting foreground patch with independent texture and brightness
  mask=(((x-rng.uniform(20,44))/rng.uniform(12,34))**2+((y-rng.uniform(20,44))/rng.uniform(12,34))**2<1)
  z[mask]=rng.uniform(-1.5,1.5)+rng.uniform(.1,1.5)*field()[mask]
 light=rng.uniform(-1.7,1.7); contrast=rng.uniform(.3,1.7)
 p[i]=np.clip(np.stack([light+rng.normal(0,.45)+contrast*(rng.uniform(.6,1.3)*z+rng.uniform(0,.55)*field()) for c in range(3)]),-2,2)
for j,b in enumerate(np.split(p,n//16)): np.save(f'/work/probe{j}.npy',b)
print(p.shape,p.min(),p.max())
