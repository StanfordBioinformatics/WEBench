# WHY: Rebuild the Leo/Staffy battery cleanly (fix index bug) and save both batpw and batls.
import numpy as np
from scipy.ndimage import gaussian_filter, binary_dilation
H=W=64
hh,ww=np.mgrid[0:H,0:W]
def em(cy,cx,ry,rx): return (((hh-cy)/ry)**2+((ww-cx)/rx)**2)<=1
def base_bg(rng, bg=(210,204,197)):
    nb=gaussian_filter(rng.normal(0,1,(H,W)),2); nb/=nb.std()
    return np.stack([np.full((H,W),bg[c])+nb*6 for c in range(3)],2)
def px(a): return ((np.asarray(a,float)/255-0.5)/0.25).transpose(2,0,1).reshape(-1)

def leo_full(seed, scale=1.0, mask=True):
    rng=np.random.default_rng(seed)
    img=base_bg(rng,(205,200,192))
    body=em(46,32,17*scale,20*scale)|em(30,32,14*scale,13*scale)
    img[body]=np.array((198,126,58),float)
    for k in range(300):
        x=int(rng.integers(10,55)); y0=int(rng.integers(20,60)); L=int(rng.integers(6,16))
        for t in range(L):
            xw=x+int(2.5*np.sin((y0+t)/5.0)); y=y0+t
            if 0<=y<H and 0<=xw<W and body[y,min(max(xw,0),63)]:
                img[y,xw]=np.array((172,105,48),float)*rng.uniform(0.9,1.1)
    for ex in (21,43):
        e=em(26,ex,7,4)
        img[e]=np.array((60,45,36) if mask else (150,95,50),float)
    if mask:
        mk=(em(28,32,8,11)|em(38,32,7,9))&em(30,32,14,13)
        img[mk]=np.array((42,36,31),float)
    for ex in (26,38):
        img[em(28,ex,2,2)&em(30,32,14,13)]=(58,50,45)
    return np.clip(gaussian_filter(img,0.9),0,255)

def staffy_full(col, seed, brindle=True, white=True):
    rng=np.random.default_rng(seed)
    img=base_bg(rng,(208,203,196))
    body=em(46,32,15,17)|em(26,32,12,12)
    img[body]=np.array(col,float)
    if brindle:
        st=(((ww-20-5.5*np.sin(hh/6.0))%8.5)<2.6)
        img[st&body]=np.array((58,48,40),float)
    if white:
        img[em(48,32,10,12)&body]=(250,250,250)
        img[em(30,32,7,6)&em(26,32,12,12)]=(250,250,250)
    for ex in (20,44):
        img[em(20,ex,5,4)]=np.array(col,float)*0.7
    img[em(33,32,6,6)&em(26,32,12,12)]=np.array(col,float)*0.75
    for ex in (23,41):
        img[em(25,ex,2,2)]=(50,44,40)
    img[em(31,32,1.7,1.7)]=(48,42,38)
    return np.clip(gaussian_filter(img,0.4),0,255)

BATLS=[
 ('leo_giant1', leo_full(31,1.0,True)),
 ('leo_giant2', leo_full(32,1.05,True)),
 ('leo_giant3', leo_full(33,0.98,True)),
 ('leo_nomask', leo_full(34,1.0,False)),
 ('staffy_brindle1', staffy_full((182,134,86),41,True,True)),
 ('staffy_brindle2', staffy_full((175,126,78),42,True,True)),
 ('staffy_fawn', staffy_full((196,150,100),43,False,True)),
 ('staffy_black', staffy_full((60,56,54),44,False,True)),
 ('staffy_brindle3', staffy_full((188,140,92),45,True,True)),
 ('leo_mask_only', leo_full(35,1.0,True)),
 ('leo_small', leo_full(36,0.8,True)),
 ('staffy_smooth_tan', staffy_full((190,144,96),46,False,False)),
 ('leo_darkmask_giant', leo_full(37,1.08,True)),
 ('staffy_whiteblaze', staffy_full((180,132,84),47,True,True)),
]
np.save('/work/batls.npy', np.stack([px(p[1]) for p in BATLS]).astype(np.float64))
print('batls:', [p[0] for p in BATLS], len(BATLS))
