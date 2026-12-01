# WHY: Final confirmation battery: 5 Pom-typical probes (tiny profuse saturated-orange fluffball,
# fox face, plume tail), 5 Wheaten-typical probes (pale wheat shaggy coat, fall over eyes, beard,
# flop ears), 3 BSH-typical (mid-grey chonk plush, copper eyes), 3 RBlue-typical (dark slate slim
# sleek, green eyes). Compare mean responses u1 vs u2 on Pom/Wheaten classes and u9 vs u11 on
# BSH/RBlue classes.
import numpy as np
from scipy.ndimage import gaussian_filter
H=W=64
hh,ww=np.mgrid[0:H,0:W]
def em(cy,cx,ry,rx): return (((hh-cy)/ry)**2+((ww-cx)/rx)**2)<=1
def base_bg(rng,bg=(212,206,199)):
    nb=gaussian_filter(rng.normal(0,1,(H,W)),2); nb/=nb.std()
    return np.stack([np.full((H,W),bg[c])+nb*6 for c in range(3)],2)
def px(a): return ((np.asarray(a,float)/255-0.5)/0.25).transpose(2,0,1).reshape(-1)

def pom_probe(seed,col=(230,140,62),hi=(255,205,150)):
    rng=np.random.default_rng(seed)
    img=base_bg(rng)
    # profuse radial fluffball
    body=em(40,32,15,14); head=em(24,32,10,9.5)
    img[body|head]=np.array(col,float)
    # radial stand-off fur streaks
    for k in range(230):
        cy,cx=rng.uniform(22,48),rng.uniform(16,48)
        a=rng.uniform(0,2*np.pi); L=rng.uniform(4,9)
        for t in range(int(L)):
            y=int(cy+t*np.sin(a)); x=int(cx+t*np.cos(a))
            if 0<=y<H and 0<=x<W and (em(40,32,17,16)|em(24,32,12,11))[y,x]:
                img[y,x]=np.array(hi,float)*rng.uniform(0.9,1.05)
    # plume tail
    img[em(26,18,7,5)]=np.array(hi,float)
    # erect ears
    for ex in (25,39): img[em(17,ex,5,3)]=np.array(col,float)*0.85
    # foxy muzzle lighter
    img[em(28,32,4,4.5)&head]=np.array(hi,float)
    for ex in (28,36): img[em(23,ex,1.8,1.8)&head]=(50,42,40)
    img[em(29,32,1.5,1.5)&head]=(55,45,40)
    return np.clip(gaussian_filter(img,0.55),0,255)

def wheaten_probe(seed,col=(226,199,152),fall=(210,180,132)):
    rng=np.random.default_rng(seed)
    img=base_bg(rng)
    body=em(44,32,13,16); head=em(22,32,10,9)
    img[body|head]=np.array(col,float)
    # flop ears
    for ex in (16,48): img[em(24,ex,8,4)]=np.array(col,float)*0.85
    # shaggy vertical falls over body and head
    for k in range(260):
        x=int(rng.integers(14,50)); y0=int(rng.integers(14,56)); L=int(rng.integers(8,22))
        for t in range(L):
            xw=x+int(3*np.sin((y0+t)/3.6)); y=y0+t
            if 0<=y<H and 0<=xw<W and (body|head)[y,min(max(xw,0),63)]:
                img[y,xw]=np.array(fall,float)*rng.uniform(0.9,1.08)
    # fall over eyes
    for x in range(24,41):
        for y in range(16,24):
            if head[y,x] and rng.random()<0.85:
                img[y,x]=np.array(fall,float)*rng.uniform(0.9,1.05)
    # beard
    img[em(28,32,5,6)&head]=np.array(fall,float)
    img[em(29,32,1.6,1.6)&head]=(60,52,48)
    return np.clip(gaussian_filter(img,0.7),0,255)

def bsh_probe(seed,col=(152,158,166)):
    rng=np.random.default_rng(seed)
    img=base_bg(rng)
    head=em(30,32,17,16)  # big round chonk head fills much of frame
    body=em(48,32,12,18)
    img[head|body]=np.array(col,float)
    # dense plush texture
    n=gaussian_filter(rng.normal(0,1,(H,W)),0.8); n/=n.std()
    for c in range(3): img[:,:,c]=np.where(head|body,img[:,:,c]+n*14,img[:,:,c])
    # small ears
    for ex in (20,44): img[em(15,ex,5,4)]=np.array(col,float)*0.9
    # big copper eyes
    for ex in (26,38): img[em(29,ex,3.2,3.4)&head]=np.array((212,128,48),float)
    img[em(37,32,2.2,2.2)&head]=(70,58,52)
    return np.clip(gaussian_filter(img,0.5),0,255)

def rblue_probe(seed,col=(98,106,120)):
    rng=np.random.default_rng(seed)
    img=base_bg(rng)
    head=em(30,32,14,11)  # slim wedge head
    body=em(48,32,11,16)
    img[head|body]=np.array(col,float)
    # sleek short texture
    n=gaussian_filter(rng.normal(0,1,(H,W)),0.7); n/=n.std()
    for c in range(3): img[:,:,c]=np.where(head|body,img[:,:,c]+n*5,img[:,:,c])
    # big pointed ears
    for ex in (22,42): img[em(15,ex,8,4)]=np.array(col,float)*0.92
    # green eyes
    for ex in (27,37): img[em(29,ex,2.8,3.0)&head]=np.array((110,180,105),float)
    img[em(37,32,2.0,2.0)&head]=(60,55,60)
    return np.clip(gaussian_filter(img,0.35),0,255)

probes=[]
for s in range(5): probes.append(('pom%d'%s, pom_probe(101+s)))
for s in range(5): probes.append(('wheaten%d'%s, wheaten_probe(201+s)))
for s in range(3): probes.append(('bsh%d'%s, bsh_probe(301+s)))
for s in range(3): probes.append(('rblue%d'%s, rblue_probe(401+s)))
X=np.stack([px(p[1]) for p in probes])
np.save('/work/final.npy',X.astype(np.float64))
print([p[0] for p in probes])
