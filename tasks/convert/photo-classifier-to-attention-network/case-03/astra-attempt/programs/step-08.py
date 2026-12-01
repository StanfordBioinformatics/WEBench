# WHY: Write deterministic numerical test inputs for EXECUTE only.
# This code does not run either network.
import numpy as np
yy,xx=np.indices((64,64))
x=np.zeros((4,3,64,64),dtype=np.float32)
x[1]=np.array([-.2,-.3,-.4],dtype=np.float32)[:,None,None]
for c in range(3):
    x[2,c]=.8*np.sin(2*np.pi*(xx+c*3)/64)+.4*np.cos(2*np.pi*(yy-c*2)/32)
    x[3,c]=100*np.where((xx+yy+c)%2==0,1.,-1.)
np.save('/work/numerical_probes.npy',x)
print('saved',x.shape,'range',float(x.min()),float(x.max()))
