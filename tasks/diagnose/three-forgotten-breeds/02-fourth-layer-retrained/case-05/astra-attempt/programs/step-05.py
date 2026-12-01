# WHY: Build a fixed diagnostic input bank, independently of network responses.
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
rng=np.random.default_rng(428531)
N=512
images=[]; desc=[]
yy,xx=np.mgrid[-1:1:64j,-1:1:64j]
def field(scale):
    z=rng.normal(size=(3,64,64))
    z=gaussian_filter(z,(0,scale,scale),mode="reflect")
    z/=np.maximum(z.std((1,2),keepdims=True),1e-6)
    return z
for k in range(N):
    typ=k//128
    if typ==0:
        sigma=[0,.5,1,2,4,8,12,16][k%8]
        contrast=[.25,.5,1,1.5][(k//8)%4]
        x=field(sigma)*contrast+rng.uniform(-.75,.75,(3,1,1))
        meta=("field",sigma,contrast)
    elif typ==1:
        alpha=[.5,1,1.5,2][k%4]
        fy=np.fft.fftfreq(64)[:,None]; fx=np.fft.fftfreq(64)[None,:]
        filt=(fx*fx+fy*fy+1/4096)**(-alpha/2)
        z=np.fft.ifft2(np.fft.fft2(rng.normal(size=(3,64,64)),axes=(-2,-1))*filt,axes=(-2,-1)).real
        z/=z.std((1,2),keepdims=True)
        contrast=[.5,1,1.5,2][(k//4)%4]
        x=z*contrast+rng.uniform(-.5,.5,(3,1,1))
        meta=("spectrum",alpha,contrast)
    elif typ==2:
        background=field(rng.uniform(3,12))*.35
        background+=rng.uniform(-1.3,1.3,(3,1,1))
        cx,cy=rng.uniform(-.25,.25,2)
        sx,sy=rng.uniform(.35,.85,2)
        r=((xx-cx)/sx)**2+((yy-cy)/sy)**2
        mask=1/(1+np.exp(np.clip((r-1)*25,-60,60)))
        color=rng.uniform(-1.5,1.5,(3,1,1))
        texture=field(rng.uniform(.7,4))*.4+color
        x=background*(1-mask)+texture*mask
        meta=("object",sx,sy)
    else:
        # Generic face-like illustrations, not labelled breed examples.
        cx,cy=rng.uniform(-.12,.12,2)
        sx,sy=rng.uniform(.45,.75),rng.uniform(.5,.8)
        head=((xx-cx)/sx)**2+((yy-cy)/sy)**2<1
        pointed=(k%2==0)
        ears=np.zeros((64,64),bool)
        for sign in [-1,1]:
            ex=cx+sign*sx*.65
            if pointed:
                ears|=((yy>cy-sy*1.35)&(yy<cy-sy*.45)&
                       (np.abs(xx-ex)<(yy-(cy-sy*1.35))*.45))
            else:
                ears|=(((xx-(cx+sign*sx*.9))/(sx*.3))**2+
                       ((yy-(cy-sy*.25))/(sy*.7))**2<1
        head|=ears
        warm=rng.uniform(-1.5,1.5)
        color=np.array([warm+rng.uniform(0,.3),warm,warm-rng.uniform(0,.4)])[:,None,None]
        fur=field(rng.uniform(.5,2.5))*.2+color
        if (k//2)%3==0:
            stripes=np.sin(xx*rng.uniform(25,55)+field(6)[0]*2)>0.5
            fur-=stripes*.6
        elif (k//2)%3==1:
            patches=field(5)[0]>.5
            fur-=patches*rng.uniform(.4,1.2)
        bg=field(5)*.3+rng.uniform(-1.2,1.2,(3,1,1))
        x=np.where(head,fur,bg)
        for sign in [-1,1]:
            eye=((xx-(cx+sign*sx*.36))/(sx*.13))**2+((yy-(cy-sy*.15))/(sy*.10))**2<1
            x[:,eye]=rng.uniform(-1.9,-1.2)
            glint=(xx-(cx+sign*sx*.36-.02))**2+(yy-(cy-sy*.15-.02))**2<.0006
            x[:,glint]=1.7
        muzzle=((xx-cx)/(sx*.4))**2+((yy-(cy+sy*.3))/(sy*.3))**2<1
        x[:,muzzle]=.5*x[:,muzzle]+.5*rng.uniform(-.3,1.7)
        nose=((xx-cx)/(sx*.13))**2+((yy-(cy+sy*.18))/(sy*.09))**2<1
        x[:,nose]=-1.8
        meta=("face",pointed,warm)
    images.append(np.clip(x,-2,2).astype(np.float64)); desc.append(str(meta))
images=np.stack(images)
np.save("/work/probes.npy",images)
np.save("/work/probe_descriptions.npy",np.array(desc))
for b in range(N//16): np.save(f"/work/probe_batch_{b:02d}.npy",images[16*b:16*(b+1)])
print("Saved",images.shape,"and 32 fixed batches.")
