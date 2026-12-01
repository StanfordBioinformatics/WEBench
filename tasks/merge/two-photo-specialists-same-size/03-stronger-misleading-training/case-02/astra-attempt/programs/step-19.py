# WHY: Create fixed procedural diagnostic images without outside data, labels for fitting, or network-guided optimization.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(8137)
yy,xx=np.mgrid[0:64,0:64]
imgs=[]
for n in range(8):
    cat=n<4
    bg=np.array([[.39,.45,.31],[.43,.39,.34],[.49,.52,.54],[.28,.34,.29]][n%4])
    image=np.tile(bg,(64,64,1))
    noise=gaussian_filter(rng.normal(size=(64,64)),2)
    image+=.12*noise[...,None]
    cx=32+rng.uniform(-2,2); cy=34+rng.uniform(-1,1)
    rx=19 if cat else 21; ry=22 if cat else 24
    coat=np.array([[.65,.43,.24],[.75,.73,.67],[.25,.23,.22],[.82,.66,.48],
                   [.77,.69,.53],[.25,.23,.20],[.58,.38,.23],[.82,.81,.77]][n])
    def blend(mask,color):
        nonlocal_dummy=None
        image[:]=image*(1-mask[...,None])+np.asarray(color)*mask[...,None]
    # Body and ears, with smooth boundaries.
    body=1/(1+np.exp(np.clip(((xx-cx)/27)**2+((yy-70)/32)**2-1,-10,10)*12))
    blend(body,coat*.75)
    for side in [-1,1]:
        if cat:
            ex=cx+side*14
            # Tapered triangular ear whose width grows toward the head.
            ear=(yy>4)&(yy<30)&(np.abs(xx-ex)<(yy-3)*.44)
            ear=gaussian_filter(ear.astype(float),.6)
            blend(ear,coat*.72)
            inner=(yy>9)&(yy<25)&(np.abs(xx-ex)<(yy-8)*.26)
            blend(gaussian_filter(inner.astype(float),.6),coat*.48+np.array([.15,.08,.09]))
        else:
            e=((xx-(cx+side*20))/8)**2+((yy-32)/20)**2
            blend(1/(1+np.exp(np.clip(e-1,-8,8)*10)),coat*.48)
    rad=((xx-cx)/rx)**2+((yy-cy)/ry)**2
    head=1/(1+np.exp(np.clip(rad-1,-8,8)*14))
    fur=gaussian_filter(rng.normal(size=(64,64)),.45)
    shade=.84+.15*np.clip((cy-yy)/ry,-1,1)+.10*np.clip((cx-xx)/rx,-1,1)
    color=coat[None,None,:]*shade[...,None]+.055*fur[...,None]
    if n in [0,4,6]:
        stripes=np.sin(.65*(xx-cx)+.035*(yy-cy)**2)
        color-=.15*np.maximum(stripes,0)[...,None]
    if n in [1,7]:
        color*=1-.38*np.exp(-((xx-cx)/15)**2-((yy-cy+2)/12)**2)[...,None]
    image=image*(1-head[...,None])+color*head[...,None]
    for side in [-1,1]:
        ex=cx+side*(8 if cat else 9); ey=cy-5
        eye=np.exp(-(((xx-ex)/3.7)**2+((yy-ey)/2.4)**2)*2)
        blend(eye,np.array([.12,.16,.10]) if cat else np.array([.08,.065,.04]))
        pupil=np.exp(-(((xx-ex)/1.0)**2+((yy-ey)/2.0)**2)*3)
        blend(pupil,np.array([.015,.014,.012]))
        glint=np.exp(-((xx-ex+1)**2+(yy-ey+1)**2)*3)
        blend(glint,np.array([.85,.86,.82]))
        muzzle=np.exp(-(((xx-(cx+side*4))/6)**2+((yy-(cy+7))/5)**2)*1.6)
        blend(.75*muzzle,np.clip(coat*1.2+.1,0,1))
    nose=np.exp(-(((xx-cx)/3.0)**2+((yy-cy-6)/2.0)**2)*2)
    blend(nose,np.array([.09,.065,.055]))
    mouth=np.exp(-((yy-(cy+11+0.10*np.abs(xx-cx)))/.65)**2)*np.exp(-((xx-cx)/6)**4)
    blend(.8*mouth,np.array([.12,.095,.08]))
    image=gaussian_filter(image,sigma=(.35,.35,0))
    imgs.append(((np.clip(image,0,1)-.5)/.25).transpose(2,0,1))
np.save("/work/procedural_diagnostics.npy",np.asarray(imgs))
print("Saved",np.asarray(imgs).shape,"procedural diagnostic images.")
