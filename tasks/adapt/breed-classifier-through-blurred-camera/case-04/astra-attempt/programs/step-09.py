# WHY: Freeze the analytic candidate and create nonphotographic test inputs; no network is run here.
import numpy as np
from scipy.ndimage import convolve1d
from pathlib import Path
import hashlib

data=Path("/work/analytic_candidate.npz").read_bytes()
Path("/work/answer.npz").write_bytes(data)
digest=hashlib.sha256(data).hexdigest()
Path("/work/frozen_answer.sha256").write_text(digest)
print("Frozen answer SHA-256:",digest)

rng=np.random.default_rng(37129)
p=np.empty((8,3,64,64),dtype=np.float64)
p[0]=np.array([.5,.5,.5])[:,None,None]
p[1]=np.array([.65,.45,.30])[:,None,None]
fy=np.fft.fftfreq(64)[:,None]
fx=np.fft.rfftfreq(64)[None,:]
yy,xx=np.mgrid[:64,:64]
for i in range(2,8):
    spectral=(0.015**2+fy*fy+fx*fx)**(-.5)
    spectral*=np.exp(-(.25+.15*(i-2))*(2*np.pi)**2*(fy*fy+fx*fx))
    raw=rng.standard_normal((4,64,64))
    fields=np.fft.irfft2(np.fft.rfft2(raw,axes=(-2,-1))*spectral,s=(64,64),axes=(-2,-1))
    fields/=fields.std(axis=(-2,-1),keepdims=True)
    color=.8*fields[:1]+.2*fields[1:]
    mask=np.exp(-((yy-32)**2/(17+i)**2+(xx-31)**2/(13+i)**2))
    color+=mask[None,:,:]*np.array([.5,.15,-.3])[:,None,None]
    p[i]=.5+.45*np.tanh(.7*color)
b=np.load("/work/cam_blur.npy")
y=convolve1d(convolve1d(p,b,axis=2,mode="mirror"),b,axis=3,mode="mirror")
np.save("/work/probes_clean.npy",((p-.5)/.25).astype(np.float64))
np.save("/work/probes_camera.npy",((y-.5)/.25).astype(np.float64))
print("Probe range:",p.min(),p.max(),"camera range:",y.min(),y.max())
print("Answer contains",len(np.load("/work/answer.npz").files),"arrays.")
