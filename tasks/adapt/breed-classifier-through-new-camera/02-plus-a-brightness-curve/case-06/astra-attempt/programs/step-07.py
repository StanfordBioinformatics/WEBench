# WHY: Write the declared analytic weight transformation and prepare independent diagnostic inputs; no network is evaluated here.
import numpy as np
import hashlib
from scipy.ndimage import gaussian_filter

D=np.load("/work/source_arrays.npz")
T=np.load("/work/camera_correction.npz")
names=[k for k in D.files if not k.startswith("cam_")]
assert len(names)==17
out={k:np.array(D[k],dtype=np.float64,copy=True) for k in names}
A=T["A"]
c=T["cstd"]
w=D["conv1_w"]
out["conv1_w"]=np.einsum("oihw,ij->ojhw",w,A)

# Average valid-tap occupancy for 64x64 input, stride 2, kernel 3x5,
# padding (1,2). This corrects the affine constant without pretending
# that an affine input offset commutes exactly with zero padding.
ph=np.array([np.mean((2*np.arange(32)+kh-1>=0)&
                     (2*np.arange(32)+kh-1<64)) for kh in range(3)])
pw=np.array([np.mean((2*np.arange(32)+kw-2>=0)&
                     (2*np.arange(32)+kw-2<64)) for kw in range(5)])
occupancy=ph[:,None]*pw[None,:]
out["conv1_b"]=D["conv1_b"]+np.einsum("oihw,i,hw->o",w,c,occupancy)
for k,v in out.items():
    assert v.shape==D[k].shape
    assert v.dtype==np.float64 and np.all(np.isfinite(v))
    assert np.max(np.abs(v))<=1e6
np.savez("/work/answer.npz",**out)
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
open("/work/frozen_answer.sha256","w").write(digest+"\n")
print("Saved answer SHA256:",digest)
print("Changed arrays:",[k for k in names if not np.array_equal(out[k],D[k])])
print("Maximum absolute submitted entry:",max(np.max(np.abs(v)) for v in out.values()))
print("Padding occupancy:\n",occupancy)

# Diagnostic-only procedural pictures. They are not natural photographs,
# and neither these pictures nor their eventual outputs choose any weights.
rng=np.random.default_rng(20260319)
yy,xx=np.mgrid[-1:1:64j,-1:1:64j]
pictures=[]
for i in range(16):
    lum=np.zeros((64,64))
    for sigma,amp in ((.7,.05),(2,.12),(6,.22),(14,.30)):
        t=gaussian_filter(rng.normal(size=(64,64)),sigma,mode="reflect")
        t=t/max(np.std(t),1e-12)
        lum+=amp*t
    lum=.5+.24*lum/max(np.std(lum),1e-12)
    angle=rng.uniform(0,2*np.pi)
    stripe=np.sin((xx*np.cos(angle)+yy*np.sin(angle))*rng.uniform(8,24))
    oval=np.exp(-((xx-rng.uniform(-.2,.2))/.48)**2-
                  ((yy-rng.uniform(-.15,.15))/.65)**2)
    lum+=.10*oval*stripe
    tint=rng.uniform(-.10,.10,size=(3,1,1))
    chroma=np.stack([gaussian_filter(rng.normal(size=(64,64)),8) for _ in range(3)])
    chroma=chroma/max(np.std(chroma),1e-12)*.025
    p=np.clip(lum[None]+tint+chroma,0,1)
    if i%4==0:
        p=np.clip(p*.60,0,1)
    elif i%4==1:
        p=np.clip(.35+.65*p,0,1)
    pictures.append(p)
p=np.stack(pictures)
M=D["cam_gain"][0]*D["cam_mix"]
u=.5+np.einsum("cd,ndhw->nchw",M,p-.5)
y=.5*(2*u)**D["cam_gamma"][None,:,None,None]
np.save("/work/diagnostic_original.npy",((p-.5)*4).astype(np.float32))
np.save("/work/diagnostic_camera.npy",((y-.5)*4).astype(np.float32))
print("Saved 16 paired procedural diagnostic inputs.")
