# WHY: Generate fixed synthetic diagnostic inputs; no network is evaluated in this code.
import numpy as np
rng=np.random.default_rng(9123)
z=np.zeros((4,3,64,64),dtype=np.float64)
z[1]=rng.uniform(-2,2,(3,64,64))
# Smooth multiscale colour fields, generated independently of all network weights.
for scale,amp in ((4,.5),(8,.35),(16,.2),(32,.1),(64,.05)):
    noise=rng.normal(size=(3,scale,scale))
    z[2]+=amp*np.repeat(np.repeat(noise,64//scale,axis=1),64//scale,axis=2)
z[2]=np.clip(z[2],-2,2)
yy,xx=np.mgrid[-1:1:64j,-1:1:64j]
z[3,0]=1.5*xx
z[3,1]=1.5*yy
z[3,2]=np.cos(3*np.pi*xx)*np.cos(3*np.pi*yy)
np.save("/work/diagnostic_inputs.npy",z)
print("Saved 4 synthetic inputs.")
