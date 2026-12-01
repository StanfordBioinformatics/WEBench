# WHY: Clean 2x2x2 factorial for the grey-cat group: {head shape: chonk(round, BSH-like) vs
# slim(wedge, RBlue-like)} x {coat: plush vs sleek} x {eyes: copper vs green}, same base grey
# color and background, 2 seeds each = 16 probes. This isolates which factor drives u9 vs u11
# (BSH: chonk+plush+copper; RBlue: slim+sleek+green). Plus it double-checks u10 (Mau: unspotted
# grey should not fire u10 strongly).
import numpy as np
from scipy.ndimage import gaussian_filter
H=W=64
hh,ww=np.mgrid[0:H,0:W]
def em(cy,cx,ry,rx): return (((hh-cy)/ry)**2+((ww-cx)/rx)**2)<=1
def px(a): return ((np.asarray(a,float)/255-0.5)/0.25).transpose(2,0,1).reshape(-1)
def base_bg(rng,bg=(212,208,202)):
    nb=gaussian_filter(rng.normal(0,1,(H,W)),2); nb/=nb.std()
    return np.stack([np.full((H,W),bg[c])+nb*6 for c in range(3)],2)

def grey_cat(seed, chonk, plush, copper):
    rng=np.random.default_rng(seed)
    img=base_bg(rng)
    col=np.array((138,146,158),float)
    if chonk:
        head=em(30,32,16,15); ears=(em(16,20,6,5),em(16,44,6,5)); body=em(50,32,11,17)
        eyr=3.4
    else:
        head=em(30,32,13,10); ears=(em(16,24,8,4),em(16,40,8,4)); body=em(50,32,9,15)
        eyr=2.8
    an=head|body|ears[0]|ears[1]
    img[an]=col
    if plush:
        n=gaussian_filter(rng.normal(0,1,(H,W)),0.8); n/=n.std(); amp=15
    else:
        n=gaussian_filter(rng.normal(0,1,(H,W)),0.7); n/=n.std(); amp=5
    for c in range(3): img[:,:,c]=np.where(an,img[:,:,c]+n*amp,img[:,:,c])
    for e in ears: img[e]=col*0.9
    ey=np.array((212,128,48) if copper else (110,180,105),float)
    for ex in ((26,38) if chonk else (27,37)):
        img[em(29,ex,eyr,eyr*1.05)&head]=ey
    img[em(37,32,2.2,2.2)&head]=(70,58,52)
    return np.clip(gaussian_filter(img,0.5 if plush else 0.35),0,255)

conds=[(True,True,True),(True,True,False),(True,False,True),(True,False,False),
       (False,True,True),(False,True,False),(False,False,True),(False,False,False)]
probes=[]
for ci,(ch,pl,co) in enumerate(conds):
    for s in range(2):
        nm='chonk%d_plush%d_copper%d_%d'%(ch,pl,co,s)
        probes.append((nm, grey_cat(1000+ci*10+s, ch, pl, co)))
X=np.stack([px(p[1]) for p in probes])
np.save('/work/catfact.npy',X.astype(np.float64))
print([p[0] for p in probes])
