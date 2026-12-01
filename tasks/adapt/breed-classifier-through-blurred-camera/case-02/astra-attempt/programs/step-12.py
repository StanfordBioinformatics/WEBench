# WHY: Freeze the coefficient-designed answer and prepare non-fitting diagnostic inputs; no network is run here.
import numpy as np
from scipy.ndimage import convolve1d
z=np.load("/work/source_arrays.npz")
c=np.load("/work/analytic_guarded.npz")
names=[k for k in z.files if k!="cam_blur"]
out={k:np.asarray(c[k],dtype=np.float64) for k in names}
for k,a in out.items():
    assert a.shape==z[k].shape and np.isfinite(a).all() and np.max(np.abs(a))<=1e6
np.savez("/work/answer.npz",**out)
print("Answer arrays:",len(out),"maximum magnitude:",max(abs(a).max() for a in out.values()))
print("Changed arrays:",[k for k in names if not np.array_equal(out[k],z[k])])
# Fixed procedural fields are only for execution diagnostics, never for fitting.
rng=np.random.default_rng(1729)
fy=np.fft.fftfreq(64)[:,None];fx=np.fft.fftfreq(64)[None,:]
r2=fy*fy+fx*fx
amp=(r2+(1/64)**2)**(-2.6/4)
amp[0,0]=0
photos=[]
for i in range(4):
    raw=rng.normal(size=(3,64,64))
    field=np.fft.ifft2(np.fft.fft2(raw,axes=(-2,-1))*amp,axes=(-2,-1)).real
    field/=field.std(axis=(-2,-1),keepdims=True)
    shared=field[0:1]
    color=np.sqrt(.964)*shared+np.sqrt(1-.964)*field
    p=np.clip(np.array([.472,.428,.383])[:,None,None]+.22*color,0,1)
    photos.append(p)
photos=np.asarray(photos)
camera=convolve1d(photos,z["cam_blur"],axis=-2,mode="mirror")
camera=convolve1d(camera,z["cam_blur"],axis=-1,mode="mirror")
inputs=(np.concatenate((photos,camera),axis=0)-.5)/.25
np.save("/work/fixed_diagnostic.npy",inputs)
print("Diagnostic input shape/range:",inputs.shape,(inputs.min(),inputs.max()))
