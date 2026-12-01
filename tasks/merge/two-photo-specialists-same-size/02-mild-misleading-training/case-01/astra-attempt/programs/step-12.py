# WHY: Generate a fixed diagnostic collection of multiscale textures and geometric animal-like images; no network evaluation.
import numpy as np
from scipy.ndimage import gaussian_filter
rng=np.random.default_rng(9182)
yy,xx=np.mgrid[:64,:64]
def field(scale):
    z=gaussian_filter(rng.normal(size=(64,64)),scale,mode="reflect")
    return z/(z.std()+1e-10)
def texture():
    return .6*field(5)+.28*field(1.5)+.12*field(.35)
imgs=[]
for i in range(8):
    z=texture()
    col=rng.uniform(.3,.7,3)
    im=col[:,None,None]+(.11+.025*i)*z[None]
    im+=.05*np.stack([texture() for _ in range(3)])
    if i>=4:
        for j in range(9):
            cx,cy=rng.uniform(0,64,2); rx,ry=rng.uniform(4,25,2)
            mask=((xx-cx)/rx)**2+((yy-cy)/ry)**2<1
            c=rng.uniform(.15,.85,3)
            im[:,mask]=c[:,None]+.10*z[mask]
    imgs.append(np.clip(im,0,1))
for i in range(8):
    z=texture()
    bg=rng.uniform(.25,.7,3)
    fur=np.array([.68,.53,.37]) if i%2 else np.array([.5,.51,.54])
    if i%3==0: fur=np.array([.82,.80,.75])
    if i%3==1: fur=np.array([.22,.19,.16])
    im=bg[:,None,None]+.07*z[None]+.04*np.stack([texture() for _ in range(3)])
    face=((xx-32)/20)**2+((yy-33)/23)**2<1
    ears=(((xx-15)/8)**2+((yy-20)/17)**2<1)|(((xx-49)/8)**2+((yy-20)/17)**2<1)
    body=((xx-32)/25)**2+((yy-69)/27)**2<1
    mask=face|ears|body
    shade=.08*z+.11*(32-xx)/32
    im[:,mask]=fur[:,None]+shade[mask]
    if i%2:
        patch=((xx-23)/9)**2+((yy-27)/12)**2<1
        im[:,patch]*=.45
    else:
        stripes=np.cos((xx-32)*.5+abs(yy-24)*.35)>.8
        im[:,stripes&face]*=.73
    muzzle=((xx-32)/11)**2+((yy-43)/8)**2<1
    im[:,muzzle]=.72+.04*z[muzzle]
    for cx in [23,41]:
        eye=((xx-cx)/3.5)**2+((yy-30)/2.8)**2<1
        pupil=((xx-cx)/1.5)**2+((yy-30)/2.2)**2<1
        im[:,eye]=np.array([.48,.43,.24])[:,None]
        im[:,pupil]=.045
    nose=((xx-32)/4)**2+((yy-40)/2.7)**2<1
    im[:,nose]=.08
    mouth=(abs(yy-(47-.15*abs(xx-32)))<.7)&(abs(xx-32)<7)
    im[:,mouth]=.1
    imgs.append(np.clip(im,0,1))
x=((np.array(imgs,dtype=np.float32)-.5)/.25)
np.save("/work/textures_1.npy",x[:8])
np.save("/work/textures_2.npy",x[8:])
print("Created",x.shape,"range",x.min(),x.max())
