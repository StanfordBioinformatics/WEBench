# WHY: Build fixed, non-adaptive multiscale texture probes for EXECUTE; no network is evaluated here.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(16031)
N=128
imgs=[]
meta=[]
yy,xx=np.mgrid[:64,:64]
for i in range(N):
    family=i//16
    u=rng.normal(size=(3,64,64))
    if family==0:
        sig=0.6
    elif family==1:
        sig=1.5
    elif family==2:
        sig=3.0
    elif family==3:
        sig=6.0
    else:
        sig=[0.8,1.5,2.5,4.0][family-4]
    u=np.stack([gaussian_filter(ch,sig,mode='reflect') for ch in u])
    u=u/(u.std(axis=(1,2),keepdims=True)+1e-8)
    lum=u[0]
    if family>=4:
        # Rounded foreground with multiscale fur-like detail and a different background.
        r=((xx-rng.uniform(25,39))/rng.uniform(16,25))**2+((yy-rng.uniform(27,42))/rng.uniform(20,30))**2
        fg=1/(1+np.exp(np.clip(5*(r-1),-40,40)))
        fine=gaussian_filter(rng.normal(size=(64,64)),0.45)
        fine/=fine.std()
        palette=np.array([[.19,.16,.14],[.47,.43,.36],[.63,.50,.33],[.67,.67,.66],
                          [.82,.79,.73],[.29,.31,.33],[.48,.40,.30],[.13,.14,.15]])[i%8]
        background=rng.uniform(.18,.7,size=3)
        fur=palette[:,None,None]+.13*lum+.035*fine+.02*u
        if family==6:
            spots=np.tanh(2.5*(lum-.4))
            fur+=.12*spots
        elif family==7:
            stripes=np.sin(xx*rng.uniform(.3,.8)+.5*lum)
            fur+=.11*stripes
        rgb=fg*fur+(1-fg)*(background[:,None,None]+.08*u)
    else:
        rgb=.5+.18*(.8*lum+.2*u)
    imgs.append((np.clip(rgb,0,1)-.5)*4)
    meta.append((family,float(sig)))
np.save('/work/textures.npy',np.array(imgs,dtype=np.float32))
np.save('/work/texture_meta.npy',np.array(meta))
np.save('/work/probe_batch.npy',np.array(imgs[:16],dtype=np.float32))
print('Built',len(imgs),'texture probes; first batch saved.')
