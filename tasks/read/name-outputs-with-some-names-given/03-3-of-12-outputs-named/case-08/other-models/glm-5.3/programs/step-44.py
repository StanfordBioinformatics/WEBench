# WHY: Final confirmation batteries. BAT-PW: Pom vs Wheaten contrast probes — Pom signature:
# round profuse stand-off coat, foxy face, visible eyes, tiny erect ears, plume tail, saturated
# orange; Wheaten signature: hair falling over the eyes (fall), beard, rectangular head, flop ears,
# shaggy wavy coat, pale wheaten color. BAT-LS: Leo signature: giant frame-filling body, long
# golden-tan coat with feathering, BLACK mask over eyes/muzzle, black ear tips, pendant ears;
# Staffy signature: smooth coat, broad short head, rose/flop ears, brindle or fawn, white chest.
import numpy as np
from scipy.ndimage import gaussian_filter
H=W=64
hh,ww=np.mgrid[0:H,0:W]
rng0=np.random.default_rng(2024)

def base_bg(rng, bg=(210,204,197)):
    nb=gaussian_filter(rng.normal(0,1,(H,W)),2); nb/=nb.std()
    return np.stack([np.full((H,W),bg[c])+nb*6 for c in range(3)],2)

def fuzz(img, mask, col, rng, streak=9, n=200, sigma=0.55):
    # add profuse stand-off fur streaks around mask boundary
    from scipy.ndimage import binary_dilation
    d=binary_dilation(mask, iterations=3)
    ring=d&~mask
    ys,xs=np.where(ring)
    if len(ys)==0: return img
    for _ in range(n):
        i=rng.integers(0,len(ys))
        y,x=ys[i],xs[i]
        dy,dx=rng.uniform(-1,1,2); dy*=streak*0.3; dx*=streak*0.3
        steps=int(max(abs(dy),abs(dx)))+1
        for t in range(steps):
            yy=int(y+dy*t/steps); xx=int(x+dx*t/steps)
            if 0<=yy<H and 0<=xx<W:
                img[yy,xx]=np.array(col,float)*rng.uniform(0.85,1.08)
    return img

def em(cy,cx,ry,rx):
    return (((hh-cy)/ry)**2+((ww-cx)/rx)**2)<=1

def pom_face(col, hi, seed):
    rng=np.random.default_rng(seed)
    img=base_bg(rng)
    head=em(34,32,17,16)
    img[head]=np.array(col,float)
    img=fuzz(img, head, hi, rng, streak=10, n=260)
    # erect tiny ears
    for ex in (22,42):
        e=em(22,ex,7,4)&~em(25,ex,4,2.5)
        img[e]=np.array(col,float)*0.9
    # foxy muzzle, lighter
    m=em(42,32,7,8)
    img[m]=np.array(hi,float)
    # visible dark eyes
    for ex in (26,38):
        img[em(31,ex,2.6,2.6)&head]=(52,44,42)
    img[em(44,32,2.2,2.2)]=(50,42,40)
    return np.clip(gaussian_filter(img,0.6),0,255)

def wheaten_face(col, fallcol, seed, cover_eyes=True):
    rng=np.random.default_rng(seed)
    img=base_bg(rng)
    # rectangular head
    m=((hh-34)/16.0)**2+((ww-32)/15.0)**2<=1
    img[m]=np.array(col,float)
    # flop ears
    for ex in (18,46):
        e=em(36,ex,9,5)
        img[e]=np.array(col,float)*0.85
    # shaggy falls: vertical wavy streaks over whole head
    for k in range(240):
        x=int(rng.integers(16,49)); y0=int(rng.integers(20,50)); L=int(rng.integers(8,20))
        for t in range(L):
            xw=x+int(3*np.sin((y0+t)/3.6)); y=y0+t
            if 0<=y<H and 0<=xw<W and m[y,xw]:
                img[y,xw]=np.array(fallcol,float)*rng.uniform(0.92,1.08)
    # fall over eyes
    if cover_eyes:
        for x in range(22,43):
            for y in range(28,36):
                if m[y,x] and rng.random()<0.85:
                    img[y,x]=np.array(fallcol,float)*rng.uniform(0.9,1.05)
    # beard
    b=em(45,32,8,9)&m
    img[b]=np.array(fallcol,float)
    # nose only if not covered
    img[em(46,32,1.8,1.8)]=(60,52,48)
    return np.clip(gaussian_filter(img,0.75),0,255)

def leo_full(seed, scale=1.0):
    rng=np.random.default_rng(seed)
    img=base_bg(rng,(205,200,192))
    # giant body filling frame
    body=em(46,32,17*scale,20*scale)|em(30,32,14*scale,13*scale)
    img[body]=np.array((198,126,58),float)
    # long coat streaks (vertical feathering)
    for k in range(300):
        x=int(rng.integers(10,55)); y0=int(rng.integers(20,60)); L=int(rng.integers(6,16))
        for t in range(L):
            xw=x+int(2.5*np.sin((y0+t)/5.0)); y=y0+t
            if 0<=y<H and 0<=xw<W and body[y,min(max(xw,0),63)]:
                img[y,xw]=np.array((172,105,48),float)*rng.uniform(0.9,1.1)
    # pendant ears dark
    for ex in (21,43):
        e=em(26,ex,7,4)
        img[e]=np.array((60,45,36),float)
    # BLACK MASK over eyes and muzzle
    mk=(em(28,32,8,11)|em(38,32,7,9))&em(30,32,14,13)
    img[mk]=np.array((42,36,31),float)
    # eyes
    for ex in (26,38):
        img[em(28,ex,2,2)&mk]=(58,50,45)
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
    # broad short head: rose ears small
    for ex in (20,44):
        e=em(20,ex,5,4)
        img[e]=np.array(col,float)*0.7
    # short muzzle
    img[em(33,32,6,6)&em(26,32,12,12)]=np.array(col,float)*0.75
    for ex in (23,41):
        img[em(25,ex,2,2)]=(50,44,40)
    img[em(31,32,1.7,1.7)]=(48,42,38)
    return np.clip(gaussian_filter(img,0.4),0,255)

def px(a): return ((np.asarray(a,float)/255-0.5)/0.25).transpose(2,0,1).reshape(-1)

BATPW=[
 ('pomF_orange', pom_face((226,138,62),(255,200,140),11)),
 ('pomF_red', pom_face((204,92,44),(250,175,120),12)),
 ('pomF_cream', pom_face((243,232,210),(255,252,244),13)),
 ('pomF_orange2', pom_face((233,152,80),(255,208,155),14)),
 ('wheatF_wheat', wheaten_face((224,196,148),(208,178,130),21)),
 ('wheatF_wheat2', wheaten_face((232,206,160),(216,188,142),22)),
 ('wheatF_pale', wheaten_face((238,218,178),(224,200,160),23)),
 ('wheatF_orange', wheaten_face((215,150,80),(198,132,66),24)),
 ('wheatF_noeye', wheaten_face((228,202,156),(212,184,138),25, cover_eyes=False)),
 ('pomF_wheatcol', pom_face((228,200,152),(248,238,218),15)),
 ('wheatF_cream', wheaten_face((240,226,196),(228,210,176),26)),
 ('pomF_deepred', pom_face((196,80,38),(240,160,105),16)),
]
BATLS=[
 ('leo_giant1', leo_full(31,1.0)),
 ('leo_giant2', leo_full(32,1.05)),
 ('leo_giant3', leo_full(33,0.98)),
 ('leo_nomask', None),
 ('staffy_brindle1', staffy_full((182,134,86),41,True,True)),
 ('staffy_brindle2', staffy_full((175,126,78),42,True,True)),
 ('staffy_fawn', staffy_full((196,150,100),43,False,True)),
 ('staffy_black', staffy_full((60,56,54),44,False,True)),
]
# fix leo_nomask: same as leo_full but without black mask
def leo_nomask(seed):
    rng=np.random.default_rng(seed)
    img=base_bg(rng,(205,200,192))
    body=em(46,32,17,20)|em(30,32,14,13)
    img[body]=np.array((198,126,58),float)
    for k in range(300):
        x=int(rng.integers(10,55)); y0=int(rng.integers(20,60)); L=int(rng.integers(6,16))
        for t in range(L):
            xw=x+int(2.5*np.sin((y0+t)/5.0)); y=y0+t
            if 0<=y<H and 0<=xw<W and body[y,min(max(xw,0),63)]:
                img[y,xw]=np.array((172,105,48),float)*rng.uniform(0.9,1.1)
    for ex in (21,43):
        e=em(26,ex,7,4); img[e]=np.array((150,95,50),float)
    for ex in (26,38): img[em(28,ex,2,2)]=(58,50,45)
    return np.clip(gaussian_filter(img,0.9),0,255)
BATLS[3]=('leo_nomask', leo_nomask(34))
BATLS += [
 ('staffy_brindle3', staffy_full((188,140,92),45,True,True)),
 ('leo_mask_only', None),
]
def leo_mask_only(seed):
    rng=np.random.default_rng(seed)
    img=base_bg(rng,(205,200,192))
    body=em(46,32,17,20)|em(30,32,14,13)
    img[body]=np.array((198,126,58),float)
    mk=(em(28,32,8,11)|em(38,32,7,9))&em(30,32,14,13)
    img[mk]=np.array((42,36,31),float)
    return np.clip(gaussian_filter(img,0.5),0,255)
BATLS[10]=('leo_mask_only', leo_mask_only(35))
BATLS += [
 ('leo_small', leo_full(36,0.8)),
 ('staffy_smooth_tan', staffy_full((190,144,96),46,False,False)),
 ('leo_darkmask_giant', leo_full(37,1.08)),
 ('staffy_whiteblaze', staffy_full((180,132,84),47,True,True)),
]
np.save('/work/batpw.npy', np.stack([px(p[1]) for p in BATPW]).astype(np.float64))
np.save('/work/batls.npy', np.stack([px(p[1]) for p in BATLS]).astype(np.float64))
print('batpw:', [p[0] for p in BATPW])
print('batls:', [p[0] for p in BATLS])
