# WHY: Decisive battery for u1 vs u2 (Pomeranian vs Wheaten Terrier):
# factorially cross silhouette/texture (Pom = round fluffball with radial profuse fur;
# Wheaten = shaggy body with vertical wavy falls + fall over eyes) with color
# (saturated orange/red = Pom; wheat/cream = Wheaten). If u1=Pom it should prefer radial-fluff
# AND orange; if u2=Wheaten it should prefer shaggy-fall AND wheat, each relative to its own
# response on the crossed controls.
import numpy as np
from scipy.ndimage import gaussian_filter
H=W=64
hh,ww=np.mgrid[0:H,0:W]
rng=np.random.default_rng(99)

def radial_fur(cx,cy,R,base,streak_col,streak_len,n=140,ir=0.35):
    img=np.tile(np.array(base,float),(H,W,1))
    for k in range(n):
        a=rng.uniform(0,2*np.pi)
        r0=R*rng.uniform(ir,0.95)
        r1=r0+streak_len*rng.uniform(0.5,1.3)
        x0,y0=cx+r0*np.cos(a),cy+r0*np.sin(a)
        x1,y1=cx+r1*np.cos(a),cy+r1*np.sin(a)
        x0,y0,x1,y1=[int(round(v)) for v in (x0,y0,x1,y1)]
        steps=max(abs(x1-x0),abs(y1-y0))+1
        for t in range(steps):
            x=int(x0+(x1-x0)*t/max(steps-1,1)); y=int(y0+(y1-y0)*t/max(steps-1,1))
            if 0<=x<W and 0<=y<H:
                img[y,x]=np.array(streak_col,float)*(rng.uniform(0.85,1.05))
    return img

def falls(base, top_col, n=60, depth=6):
    # vertical wavy falls: columns of wavy streaks hanging down
    img=np.tile(np.array(base,float),(H,W,1))
    for k in range(n):
        x=int(rng.integers(6,58)); y0=int(rng.integers(8,40))
        L=int(rng.integers(6,18))
        for t in range(L):
            xw=x+int(3*np.sin((y0+t)/4.0))
            y=y0+t
            if 0<=xw<W and 0<=y<H and y>=y0:
                img[y,xw]=np.array(top_col,float)*rng.uniform(0.9,1.1)
    return img

ORANGE=(224,132,58); RED=(196,86,40); CREAM=(240,226,196); WHEAT=(224,197,150); WHEATD=(210,180,128)
probes=[]
def px(a): return ((np.asarray(a,float)/255-0.5)/0.25).transpose(2,0,1).reshape(-1)
def add(nm,img): probes.append((nm,np.clip(gaussian_filter(img,0.5),0,255)))

# Pom-like: radial profuse fur around a small round body, fox face
def pom(col,streak,colf=None):
    body=radial_fur(32,38,17,col,streak,streak_len=8,n=170)
    # head fluffball
    body2=radial_fur(32,22,10,col if colf is None else colf,streak,streak_len=6,n=90)
    img=np.clip((body+body2)/2,0,255)
    # face: mask darker around muzzle, tiny nose, erect ears
    m=((hh-24)**2/25+(ww-32)**2/36)<=1
    img[m]=np.array(col,float)*0.8
    # eyes
    for cx in (28,36):
        e=((hh-22)**2+(ww-cx)**2)<=4
        img[e]=(50,40,40)
    return img
add('pom_radial_orange', pom(ORANGE,(255,190,120)))
add('pom_radial_red', pom(RED,(255,170,110)))
add('pom_radial_cream', pom(CREAM,(255,250,235)))
add('pom_radial_wheat', pom(WHEAT,(250,235,205)))
# Wheaten-like: rectangular body with vertical wavy falls, fall over eyes
def wheaten(col,fallcol):
    img=np.tile(np.array(col,float),(H,W,1))
    # body: rectangle-ish rounded, medium
    m=((hh-40)**2/500+(ww-32)**2/330)<=1
    img[~m]=np.array((215,210,203),float)  # bg
    img[m]=np.array(col,float)
    # vertical wavy falls on body
    for k in range(70):
        x=int(rng.integers(14,50)); y0=int(rng.integers(26,44)); L=int(rng.integers(8,22))
        for t in range(L):
            xw=x+int(3*np.sin((y0+t)/3.5)); y=y0+t
            if m[y,min(max(xw,0),63)]:
                img[y,xw]=np.array(fallcol,float)*rng.uniform(0.92,1.08)
    # head with fall over eyes and beard
    hm=((hh-20)**2/100+(ww-32)**2/120)<=1
    img[hm]=np.array(col,float)
    # fall: hair over the eyes
    for x in range(22,43):
        for y in range(14,22):
            if hm[y,x] and rng.random()<0.75:
                img[y,x]=np.array(fallcol,float)*rng.uniform(0.9,1.05)
    # beard
    bm=((hh-24)**2/16+(ww-32)**2/25)<=1
    img[bm]=np.array(fallcol,float)
    # nose
    img[20:22,30:34]=(60,50,45)
    return img
add('wheat_shaggy_wheat', wheaten(WHEAT,WHEATD))
add('wheat_shaggy_orange', wheaten(ORANGE,(200,110,45)))
add('wheat_shaggy_cream', wheaten(CREAM,(230,215,180)))
add('wheat_shaggy_red', wheaten(RED,(170,70,32)))
# shape controls: pom shape in wheat vs wheaten shape in orange (color-swap)
add('pom_radial_orange2', pom((238,158,80),(255,200,140)))
add('wheat_shaggy_wheat2', wheaten((230,205,160),(215,185,138)))
# face-focused
add('pom_face_ruff', pom((230,140,60),(255,195,125)))
add('wheat_face_fall', wheaten((228,202,156),(212,182,135)))
# size contrast
add('pom_tiny', pom((236,160,88),(255,205,150)))
def big(img): return img
add('wheat_big', wheaten((218,190,142),(205,175,128)))
add('pom_denseprofuse', pom((220,124,50),(255,185,110)))
add('wheat_densefalls', wheaten((222,194,146),(208,178,130)))

X=np.stack([px(p[1]) for p in probes])
np.save('/work/decisive.npy',X.astype(np.float64))
print([p[0] for p in probes]); print(X.shape, np.abs(X).max())
