# WHY: Decisive Pom-vs-Wheaten battery with extreme signature emphasis:
# Pom = tiny saturated-orange profuse radial fluffball, foxy face with VISIBLE dark eyes,
# tiny erect ears; Wheaten = leggy rectangular wheat body, wavy falls, fall COMPLETELY covering
# the eyes, beard, flop ears. Plus color-swap controls (wheat pom-shape, orange wheaten-shape)
# to isolate whether each unit keys on color or shape/texture.
import numpy as np
from scipy.ndimage import gaussian_filter
H=W=64
hh,ww=np.mgrid[0:H,0:W]
def em(cy,cx,ry,rx): return (((hh-cy)/ry)**2+((ww-cx)/rx)**2)<=1
def base_bg(rng,bg=(212,206,199)):
    nb=gaussian_filter(rng.normal(0,1,(H,W)),2); nb/=nb.std()
    return np.stack([np.full((H,W),bg[c])+nb*6 for c in range(3)],2)
def px(a): return ((np.asarray(a,float)/255-0.5)/0.25).transpose(2,0,1).reshape(-1)

def radial_streaks(img, mask, col, rng, n=260, L=9, ring=3):
    from scipy.ndimage import binary_dilation
    d=binary_dilation(mask,iterations=ring); ring_m=d&~mask
    ys,xs=np.where(ring_m)
    for _ in range(n):
        i=int(rng.integers(0,len(ys))); y,x=ys[i],xs[i]
        dy,dx=rng.uniform(-1,1,2)
        steps=int(L)
        for t in range(steps):
            yy=int(y+dy*t); xx=int(x+dx*t)
            if 0<=yy<H and 0<=xx<W:
                img[yy,xx]=np.array(col,float)*rng.uniform(0.85,1.06)
    return img

def pom_sig(seed, col=(228,138,60), hi=(255,200,140), tiny=True):
    rng=np.random.default_rng(seed)
    img=base_bg(rng)
    s=0.62 if tiny else 1.0
    body=em(42,32,15*s,14*s); head=em(23,32,10*s,9.5*s)
    img[body|head]=np.array(col,float)
    img=radial_streaks(img, body|head, hi, rng, n=300, L=10)
    # plume tail over back
    img[em(28,17,7*s,5*s)]=np.array(hi,float)
    # tiny erect ears
    for ex in (26,38): img[em(16,ex,5*s,3*s)]=np.array(col,float)*0.8
    # foxy muzzle
    img[em(27,32,4*s,4.5*s)&head]=np.array(hi,float)
    # VISIBLE dark eyes
    for ex in (28,36): img[em(22,ex,2.0*s,2.0*s)&head]=(48,40,38)
    img[em(28,32,1.6*s,1.6*s)&head]=(55,45,42)
    return np.clip(gaussian_filter(img,0.55),0,255)

def wheaten_sig(seed, col=(224,197,150), fall=(206,176,128), cover=True, leggy=True):
    rng=np.random.default_rng(seed)
    img=base_bg(rng)
    # leggy rectangular body
    if leggy:
        body=em(45,32,11,15)
        legs=(((hh>=52)&(hh<=63)&(np.abs(ww-26)<=2.5))|((hh>=52)&(hh<=63)&(np.abs(ww-38)<=2.5)))
    else:
        body=em(45,32,13,16); legs=np.zeros((H,W),bool)
    head=em(21,32,9,10)
    an=body|head|legs
    img[an]=np.array(col,float)
    # flop ears
    for ex in (15,49): img[em(23,ex,8,4)]=np.array(col,float)*0.85
    # shaggy wavy falls
    for k in range(280):
        x=int(rng.integers(14,50)); y0=int(rng.integers(14,58)); L=int(rng.integers(8,22))
        for t in range(L):
            xw=x+int(3.5*np.sin((y0+t)/3.4)); y=y0+t
            if 0<=y<H and 0<=xw<W and an[y,min(max(xw,0),63)]:
                img[y,xw]=np.array(fall,float)*rng.uniform(0.9,1.08)
    # fall over eyes: COMPLETELY cover eyes region
    if cover:
        for x in range(24,41):
            for y in range(15,26):
                if head[y,x]: img[y,x]=np.array(fall,float)*rng.uniform(0.9,1.05)
    else:
        for ex in (27,37): img[em(19,ex,1.8,1.8)&head]=(56,48,44)
    # beard
    img[em(27,32,5,6)&head]=np.array(fall,float)
    img[em(29,32,1.7,1.7)&head]=(62,54,50)
    return np.clip(gaussian_filter(img,0.75),0,255)

probes=[]
# Pom signature (orange, tiny, visible eyes)
for s in range(4): probes.append(('POM%d'%s, pom_sig(501+s)))
# Wheaten signature (wheat, leggy, fall covering eyes)
for s in range(4): probes.append(('WHEAT_cov%d'%s, wheaten_sig(601+s, cover=True)))
# Wheaten with visible eyes (ablation)
for s in range(2): probes.append(('WHEAT_eyes%d'%s, wheaten_sig(701+s, cover=False)))
# Color swap: pom shape in wheat color; wheaten shape in orange
for s in range(2): probes.append(('POM_wheatcol%d'%s, pom_sig(801+s, col=(224,197,150), hi=(248,236,214))))
for s in range(2): probes.append(('WHEAT_orangecol%d'%s, wheaten_sig(901+s, col=(222,128,52), fall=(196,108,40), cover=True)))
X=np.stack([px(p[1]) for p in probes])
np.save('/work/pomwheat.npy',X.astype(np.float64))
print([p[0] for p in probes], X.shape)
