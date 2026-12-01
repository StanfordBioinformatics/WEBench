# WHY: Prepare explicit synthetic EXECUTE inputs and record the frozen candidate hash; no network is run here.
import numpy as np, hashlib
from scipy.ndimage import gaussian_filter
G=np.load('/work/bias_geometry.npz')
x=np.zeros((8,3,64,64),dtype=np.float64)
x[1]=G['m0'][:,None,None]
x[2]=-2
x[3]=2
yy,xx=np.meshgrid(np.linspace(-1,1,64),np.linspace(-1,1,64),indexing='ij')
x[4]=np.broadcast_to(2*xx,(3,64,64))
x[5,0]=1.4*np.sin(3*np.pi*xx)
x[5,1]=1.2*np.cos(2*np.pi*yy)
x[5,2]=np.sin(np.pi*(xx+yy))
rng=np.random.default_rng(717)
for ch in range(3):
    a=gaussian_filter(rng.normal(size=(64,64)),2.5)
    x[6,ch]=np.clip(.8*a/np.std(a),-2,2)
x[7]=100*np.where((np.indices((64,64)).sum(0)%2)==0,1.,-1.)[None]
np.save('/work/smoke_inputs.npy',x.reshape(8,-1))
digest=hashlib.sha256(open('/work/answer.npz','rb').read()).hexdigest()
open('/work/frozen_answer.sha256','w').write(digest+'\n')
print('Frozen SHA256:',digest)
print('Synthetic input shape',x.shape,'range',x.min(),x.max())
