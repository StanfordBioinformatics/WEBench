# WHY: Build a fixed, non-adaptive set of synthetic texture inputs for the permitted EXECUTE interface.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(681249)
N=256
X=np.empty((N,3,64,64),dtype=np.float32)
meta=[]
yy,xx=np.mgrid[:64,:64]
palettes=np.array([[.5,.5,.5],[.25,.23,.22],[.72,.70,.66],[.58,.44,.30],
                   [.40,.43,.48],[.77,.60,.53],[.18,.18,.18],[.85,.82,.77]])
for i in range(N):
    typ=i%8
    base=palettes[(i//8)%8]
    n=rng.normal(size=(3,64,64))
    gray=rng.normal(size=(64,64))
    if typ==0:
        f=n
    elif typ==1:
        f=np.stack([gaussian_filter(z,1) for z in n])
    elif typ==2:
        f=np.stack([gaussian_filter(z,3) for z in n])
    elif typ==3:
        f=np.stack([gaussian_filter(z,7) for z in n])
    elif typ==4:
        f=np.stack([gaussian_filter(gray,.7)+.2*gaussian_filter(z,2) for z in n])
    elif typ==5:
        f=np.stack([gaussian_filter(gray,2)+.2*gaussian_filter(z,3) for z in n])
    elif typ==6:
        angle=rng.uniform(0,np.pi)
        striped=np.sin((xx*np.cos(angle)+yy*np.sin(angle))*rng.uniform(.3,1.3)+rng.uniform(0,6.28))
        f=np.stack([striped+.5*gaussian_filter(z,.8) for z in n])
    else:
        spots=gaussian_filter(gray,2)
        spots=(spots>np.quantile(spots,.65)).astype(float)
        f=np.stack([spots+.15*gaussian_filter(z,1) for z in n])
    f=(f-f.mean(axis=(1,2),keepdims=True))/(f.std(axis=(1,2),keepdims=True)+1e-8)
    contrast=[.08,.15,.23,.32][i//64]
    pix=np.clip(base[:,None,None]+contrast*f,0,1)
    X[i]=(pix-.5)/.25
    meta.append([typ,(i//8)%8,i//64])
np.save("/work/probes.npy",X)
np.save("/work/probes_meta.npy",np.array(meta))
for k in range(16):
    np.save(f"/work/probes_{k:02d}.npy",X[k*16:(k+1)*16])
print("Saved fixed probes:",X.shape,"range",X.min(),X.max())
