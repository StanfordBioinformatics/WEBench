# WHY: Construct a fixed, nonadaptive bank of synthetic image probes; this code does not evaluate the network.
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
rng=np.random.default_rng(17713)
images=[]; meta=[]
yy,xx=np.mgrid[:64,:64]
for kind in range(8):
    for rep in range(32):
        z=rng.normal(size=(3,64,64))
        if kind==0:
            sig=[.4,1.,2.,4.,8.,12.,16.,24.][rep%8]
            a=gaussian_filter(z,(0,sig,sig))
        elif kind in [1,2]:
            a=np.zeros_like(z)
            for sig in [.5,1.,2.,4.,8.,16.]:
                v=gaussian_filter(rng.normal(size=z.shape),(0,sig,sig))
                v/=v.std(axis=(1,2),keepdims=True)+1e-8
                a+=v*(sig**(.15 if kind==1 else .65))
        elif kind==3:
            a=np.zeros_like(z)
            for k in range(12):
                cx,cy=rng.uniform(0,64,2); sx,sy=rng.uniform(3,25,2)
                a+=rng.normal(size=(3,1,1))*np.exp(-.5*((xx-cx)**2/sx**2+(yy-cy)**2/sy**2))
            a+=.15*gaussian_filter(z,(0,.7,.7))
        elif kind==4:
            f=gaussian_filter(z,(0,3,3))
            a=np.tanh(f/(f.std()+1e-8)*2)
        elif kind==5:
            a=np.zeros_like(z)
            for k in range(12):
                theta=rng.uniform(0,2*np.pi); period=rng.uniform(3,40); phase=rng.uniform(0,2*np.pi)
                a+=rng.normal(size=(3,1,1))*np.sin((xx*np.cos(theta)+yy*np.sin(theta))*2*np.pi/period+phase)
        elif kind==6:
            a=gaussian_filter(z,(0,1.1,1.1))
            v=gaussian_filter(rng.normal(size=(64,64)),6)
            a+=(v/(v.std()+1e-8))[None]*.5
        else:
            a=gaussian_filter(z,(0,2,2))
            a=(a>a.mean(axis=(1,2),keepdims=True)).astype(float)
            a=gaussian_filter(a,(0,.7,.7))
        a-=a.mean(axis=(1,2),keepdims=True)
        a/=a.std(axis=(1,2),keepdims=True)+1e-8
        gray=a.mean(0,keepdims=True)
        color=[0.,.15,.4,1.][rep%4]
        a=gray+color*(a-gray)
        a/=a.std()+1e-8
        a=a*rng.uniform(.35,1.1)+rng.uniform(-.8,.8,size=(3,1,1))
        images.append(np.clip(a,-2,2).astype(np.float32)); meta.append((kind,rep))
images=np.stack(images)
for b in range(16): np.save('/work/texture_%02d.npy'%b,images[16*b:16*b+16])
np.save('/work/texture_meta.npy',np.array(meta))
print('Prepared',len(images),'fixed probes in 16 batches.')
