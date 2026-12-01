# WHY: Build 16 targeted probes: cat coat patterns (ticked vs striped tabby) to split
# Abyssinian / Maine Coon / Shiba among u0,u6,u9; white-dog variants (pure white vs
# gray/tan ear patches) to split Great Pyrenees vs Samoyed among u2,u3.
import numpy as np, json, os
from scipy.ndimage import gaussian_filter

def draw2(sp, seed):
    base=np.array(sp['base'],float); pattern=sp['pattern']; A=set(sp['accents'])
    bg=np.array(sp['bg'],float); ears=sp['ears']; fluff=sp['fluff']; cat=sp['cat']
    rng=np.random.default_rng(seed)
    yy,xx=np.mgrid[0:64,0:64]
    img=np.ones((64,64,3))*bg+gaussian_filter(rng.normal(0,1,(64,64)),8)[:,:,None]*10
    cx,cy=32,41; rx,ry=(10,13) if cat else (15,17)
    hx,hy=32,15; hr=9.5 if cat else 9
    body=(((xx-cx)/rx)**2+((yy-cy)/ry)**2)<=1
    head=((xx-hx)**2+(yy-hy)**2)<=hr**2
    ear=np.zeros((64,64),bool)
    for s in(-1,1):
        if ears=='pointy':
            ex=hx+s*hr*0.62
            ear|=(np.abs(xx-ex)<=0.52*hr*(1.3-(hy-yy)/hr))&(yy<=hy)&(yy>=hy-1.3*hr)
        else:
            exx=hx+s*hr*1.05; eyy=hy+hr*0.3
            ear|=(((xx-exx)/(0.42*hr))**2+((yy-eyy)/(1.0*hr))**2)<=1
    mask=body|head|ear
    col=np.ones((64,64,3))*base
    if pattern=='ticked':
        col*=(0.72+0.28*(0.5+0.5*np.sin(yy*2.2+0.7)))[:,:,None]
        col*=(1+0.10*rng.normal(0,1,(64,64)))[:,:,None]
    elif pattern=='stripes':
        d=(np.sin((xx-cx)*0.75)>0.15)&mask
        col[d]*=0.45
        d2=(np.sin((xx-hx)*1.1+0.6)>0.3)&head
        col[d2]*=0.36
    if fluff>0:
        col+=gaussian_filter(rng.normal(0,1,(64,64)),2.2+1.3*fluff)[:,:,None]*16*fluff
    col+=rng.normal(0,2.5,(64,64,3))
    if 'urajiro' in A:
        col[mask&(yy>cy-ry*0.05)]=np.array([246,240,228],float)
        col[head&(yy>hy+2)]=np.array([246,240,228],float)
    if 'white_chest' in A:
        e=(((xx-cx)/(rx*0.5))**2+((yy-(cy-ry*0.5))/(ry*0.9))**2)<=1
        col[e&body]=np.array([248,245,238],float)
    if 'sesame' in A:
        sp2=rng.random((64,64))<0.22
        col[sp2&mask]*=0.28
    if 'tan_ears' in A: col[ear]=np.array([165,105,58],float)
    if 'gray_ears' in A: col[ear]=np.array([145,145,150],float)
    if 'gray_patch' in A: col[head]=col[head]*0.55+np.array([62,62,66],float)
    if 'tan_points' in A:
        cheek=(yy>hy+3)&(np.abs(xx-hx)<hr*0.9)
        col[cheek]=np.array([170,110,66],float)
        ch=(((xx-cx)/(rx*0.35))**2+((yy-(cy-ry*0.4))/(ry*0.3))**2)<=1
        col[ch&body]=np.array([175,115,70],float)
        col[body&(yy>cy+ry*0.6)]=np.array([170,110,66],float)
    if 'black_face' in A: col[head]=np.array([38,32,30],float)
    img=np.where(mask[:,:,None],col,img)
    m=gaussian_filter(mask.astype(float),0.6+0.4*fluff)
    img=img*m[:,:,None]+bg*(1-m)[:,:,None]
    return np.clip(img,0,255)

specs=[
 ("aby_ruddy_ticked", dict(base=[172,110,62],pattern='ticked',accents=[],bg=[150,140,125],ears='pointy',fluff=0.15,cat=True)),
 ("aby_sorrel_ticked",dict(base=[176,95,52], pattern='ticked',accents=[],bg=[150,140,125],ears='pointy',fluff=0.15,cat=True)),
 ("aby_blue_ticked",   dict(base=[148,142,132],pattern='ticked',accents=[],bg=[150,140,125],ears='pointy',fluff=0.15,cat=True)),
 ("aby_fawn_ticked",   dict(base=[195,165,125],pattern='ticked',accents=[],bg=[150,140,125],ears='pointy',fluff=0.15,cat=True)),
 ("cat_ruddy_solid",  dict(base=[172,110,62],pattern='none',   accents=[],bg=[150,140,125],ears='pointy',fluff=0.15,cat=True)),
 ("mc_brown_tabby",   dict(base=[150,110,70],pattern='stripes',accents=['white_chest'],bg=[150,140,125],ears='pointy',fluff=1.0,cat=True)),
 ("mc_dark_tabby",    dict(base=[105,80,58], pattern='stripes',accents=[],bg=[150,140,125],ears='pointy',fluff=0.9,cat=True)),
 ("mc_solid_brown",   dict(base=[115,88,62], pattern='none',   accents=[],bg=[150,140,125],ears='pointy',fluff=1.0,cat=True)),
 ("shiba_red_urajiro",dict(base=[215,130,60],pattern='none',   accents=['urajiro'],bg=[110,140,90],ears='pointy',fluff=0.5,cat=False)),
 ("shiba_red_solid",  dict(base=[215,130,60],pattern='none',   accents=[],bg=[110,140,90],ears='pointy',fluff=0.5,cat=False)),
 ("shiba_sesame",     dict(base=[205,120,55],pattern='none',   accents=['sesame'],bg=[110,140,90],ears='pointy',fluff=0.5,cat=False)),
 ("shiba_blacktan",   dict(base=[32,27,25],  pattern='none',   accents=['tan_points'],bg=[110,140,90],ears='pointy',fluff=0.3,cat=False)),
 ("samo_pure_white",  dict(base=[250,250,250],pattern='none',  accents=[],bg=[110,140,90],ears='pointy',fluff=1.5,cat=False)),
 ("pyr_gray_patches", dict(base=[250,250,250],pattern='none', accents=['gray_ears','gray_patch'],bg=[110,140,90],ears='floppy',fluff=1.2,cat=False)),
 ("pyr_tan_ears",     dict(base=[250,250,250],pattern='none', accents=['tan_ears'],bg=[110,140,90],ears='floppy',fluff=1.2,cat=False)),
 ("samo_biscuit",     dict(base=[240,230,206],pattern='none', accents=[],bg=[110,140,90],ears='pointy',fluff=1.5,cat=False)),
]
X=np.stack([draw2(s[1],5000+i).transpose(2,0,1).reshape(-1)/63.75-2. for i,s in enumerate(specs)]).astype(np.float64)
np.save('/work/probe3.npy',X)
json.dump([s[0] for s in specs],open('/work/probe3_names.json','w'))
print(os.path.exists('/work/probe3.npy'), X.shape)
