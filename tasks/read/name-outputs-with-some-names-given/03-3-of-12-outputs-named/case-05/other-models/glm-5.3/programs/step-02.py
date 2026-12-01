# WHY: Construct 16 synthetic probe images (12 breed prototypes + 4 controls) in
# standardized pixel space. EXECUTE will run the network on them later; anchor units
# 7/8/11 will tell us whether synthetic color/texture/pattern probes drive the
# correct semantic units.
import numpy as np
from scipy.ndimage import gaussian_filter
import json

def draw(base, pattern, accents, bg, ears, fluffy, seed):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:64, 0:64].astype(float), None
    yy = np.mgrid[0:64,0:64][0].astype(float); xx = np.mgrid[0:64,0:64][1].astype(float)
    bgimg = np.ones((64,64,3))*np.array(bg,float)
    bgimg += gaussian_filter(rng.normal(0,1,(64,64)),8)[:,:,None]*10
    cx, cy = 32+rng.uniform(-3,3), 40+rng.uniform(-2,2)
    rx, ry = 15+rng.uniform(-1,1), 18+rng.uniform(-1,1)
    body = (((xx-cx)/rx)**2+((yy-cy)/ry)**2)<=1
    hx, hy = cx+rng.uniform(-2,2), 17+rng.uniform(-1,1)
    hr = 9+rng.uniform(-1,1)
    head = ((xx-hx)**2+(yy-hy)**2)<=hr**2
    ear = np.zeros((64,64), bool)
    if ears=='pointy':
        for s in (-1,1):
            ex = hx+s*hr*0.6
            ear |= (np.abs(xx-ex)<=0.55*hr*(1.25-(hy-yy)/hr)) & (yy<=hy) & (yy>=hy-1.25*hr)
    else:
        for s in (-1,1):
            ex = hx+s*hr*1.05; ey = hy+hr*0.3
            ear |= (((xx-ex)/(0.42*hr))**2+((yy-ey)/(1.0*hr))**2)<=1
    mask = body|head|ear
    col = np.ones((64,64,3))*np.array(base,float)
    if fluffy>0:
        col += gaussian_filter(rng.normal(0,1,(64,64)),2.5+1.5*fluffy)[:,:,None]*16*fluffy
    col += rng.normal(0,2.5,(64,64,3))
    if pattern=='stripes':
        dark = (np.sin((xx-cx)*0.8+rng.uniform(0,3))>0.1)&mask
        col[dark]*=0.55
    elif pattern=='rosettes':
        for _ in range(10):
            px = cx+rng.uniform(-0.8,0.8)*rx; py = cy+rng.uniform(-0.8,0.8)*ry
            r = rng.uniform(2,4)
            col[(np.abs(xx-px)<r)&(np.abs(yy-py)<r*0.8)&mask]*=0.4
    elif pattern=='ticked':
        col *= (0.85+0.15*np.sin(yy*1.8))[:,:,None]
    elif pattern=='wiry':
        col += gaussian_filter(rng.normal(0,1,(64,64)),0.7)[:,:,None]*35
    elif pattern=='wavy':
        col += (4*np.sin(yy*0.8+xx*0.3))[:,:,None]
    if 'underside_white' in accents:
        col[body&(yy>cy+ry*0.1)] = np.array([250,247,240],float)
    if 'white_chest' in accents:
        e = (((xx-cx)/(rx*0.5))**2+((yy-(cy-ry*0.55))/(ry*0.45))**2)<=1
        col[e&body] = np.array([248,245,238],float)
    if 'black_face' in accents:
        col[head] = np.array([38,32,30],float)
    if 'tan_points' in accents:
        col[head&(yy>hy)] = np.array([170,110,66],float)
        chest = (((xx-cx)/(rx*0.35))**2+((yy-(cy-ry*0.4))/(ry*0.3))**2)<=1
        col[chest&body] = np.array([175,115,70],float)
        col[body&(yy>cy+ry*0.6)] = np.array([170,110,66],float)
    if 'gray_patch' in accents:
        col[head] = col[head]*0.55+np.array([60,60,64],float)
    img = np.where(mask[:,:,None], col, bgimg)
    m = gaussian_filter(mask.astype(float),0.6)
    img = img*m[:,:,None] + bgimg*(1-m)[:,:,None]
    return img

specs = [
 dict(name='aby',    base=[170,112,66], pattern='ticked',  accents=[], bg=[150,140,125], ears='pointy', fluffy=0.3),
 dict(name='bengal', base=[198,155,96], pattern='rosettes',accents=[], bg=[110,140,90],  ears='pointy', fluffy=0.3),
 dict(name='maine',  base=[150,112,78], pattern='stripes', accents=['white_chest'], bg=[150,140,125], ears='pointy', fluffy=1.0),
 dict(name='pomer',  base=[232,150,68], pattern='none',     accents=[], bg=[150,140,125], ears='pointy', fluffy=1.4),
 dict(name='shiba',  base=[205,125,62], pattern='none',     accents=['underside_white'], bg=[110,140,90], ears='pointy', fluffy=0.6),
 dict(name='wheaten',base=[219,192,140],pattern='wavy',    accents=[], bg=[150,140,125], ears='floppy', fluffy=0.8),
 dict(name='pyren',  base=[250,248,244],pattern='none',    accents=['gray_patch'], bg=[110,140,90], ears='floppy', fluffy=1.2),
 dict(name='pug',    base=[208,182,144],pattern='none',    accents=['black_face'], bg=[150,140,125], ears='floppy', fluffy=0.2),
 dict(name='samo',   base=[250,248,242],pattern='none',    accents=[], bg=[150,140,125], ears='pointy', fluffy=1.3),
 dict(name='minpin', base=[32,30,34],   pattern='none',    accents=['tan_points'], bg=[110,140,90], ears='pointy', fluffy=0.1),
 dict(name='newf',   base=[28,26,30],   pattern='none',    accents=[], bg=[110,140,90], ears='floppy', fluffy=0.8),
 dict(name='scottie',base=[45,38,36],   pattern='wiry',    accents=[], bg=[150,140,125], ears='pointy', fluffy=0.2),
]
imgs=[]; labels=[]
for i,s in enumerate(specs):
    im = draw(s['base'], s['pattern'], s['accents'], s['bg'], s['ears'], s['fluffy'], 1000+i)
    imgs.append(im); labels.append(s['name'])
# controls
for j,(c,nm) in enumerate([([135,135,135],'graybg'),([250,250,250],'white_blob'),([30,30,30],'black_blob'),([230,150,70],'orange_blob')]):
    rng=np.random.default_rng(2000+j)
    yy,xx=np.mgrid[0:64,0:64]
    img=np.ones((64,64,3))*[150,140,125]
    msk=(((xx-32)/18.)**2+((yy-32)/20.)**2)<=1
    img[msk]=np.array(c,float)
    imgs.append(img); labels.append(nm)
X=np.stack([np.clip(im,0,255).transpose(2,0,1).reshape(-1)/63.75-2.0 for im in imgs]).astype(np.float64)
np.save('/work/pilot.npy', X)
json.dump(labels, open('/work/pilot_labels.json','w'))
print("saved", X.shape, "labels", labels)
print("range", X.min(), X.max())
