# WHY: Build realistic procedural pet photos (64x64, supersampled 4x) with per-breed coat
# colors, markings and textures from world knowledge. These are inputs for EXECUTE.
import numpy as np
from scipy.ndimage import gaussian_filter

S4 = 4; H = 64*S4  # render at 256, downsample

def down(img):
    return img.reshape(H//S4, S4, H//S4, S4, 3).mean(axis=(1,3))

def smooth_noise(rng, sigma, shape=(H,H)):
    return gaussian_filter(rng.normal(0,1,shape), sigma)

def fur(rng, mask, base, coat_len, shade=True):
    # base color image inside mask + fur texture
    img = np.ones((H,H,3))*np.array(base)
    fine = smooth_noise(rng,0.7)[...,None]*6           # fine grain
    streak = smooth_noise(rng,(2.5,0.4))[...,None]*(6+18*coat_len)  # directional hair
    blotch = smooth_noise(rng,3.0)[...,None]*(8*coat_len)
    img = img + fine + streak + blotch
    if shade:
        yy,xx = np.mgrid[0:H,0:H]
        sh = 1.0 + 0.18*np.cos((yy/H)*1.1+0.4) + 0.22*np.sin((xx/H)*1.3)
        img = img*sh[...,None]
    img[~mask] = 0
    return img

def ellipse_mask(ay,ax,cy,cx,ry,rx):
    yy,xx = np.mgrid[0:H,0:H]
    return (((yy-cy)/ry)**2 + ((xx-cx)/rx)**2) <= 1.0

def scene(rng, bg_col=(150,145,138), floor=(120,100,80), floor_y=0.62):
    yy,xx = np.mgrid[0:H,0:H].astype(float)
    img = np.zeros((H,H,3))
    top = np.array(bg_col); bot = np.array(floor)
    t = np.clip((yy/H - floor_y)/(1-floor_y+1e-9),0,1)
    for c in range(3):
        img[...,c] = top[c]*(1-t) + bot[c]*t
    img += smooth_noise(rng,6)[...,None]*14
    img += rng.normal(0,2,(H,H,1))
    return np.clip(img,0,255)

def draw_animal(rng, kind, size, ear, coat_len, base, head_col=None,
                point=None, gloves=False, saddle=None, tan=None, white_parts=None,
                ticking=None, patches=None, urajiro=None, blaze=False,
                eye_col=(35,28,22), big=False, tail='curl'):
    # geometry (in 64-space, scaled by S4)
    s = 1.6 if big else 1.0
    body_cy, body_cx, body_ry, body_rx = 40*s*1.2, 32, 11*s*size, 16*s*size
    hy, hx, hr = 20, 32, 9*size*(1.15 if kind=='dog' else 1.0)
    if kind=='dog': hy=18
    body = ellipse_mask(None,None,body_cy,body_cx,body_ry,body_rx)
    # legs
    legs = np.zeros((H,H),bool)
    for i,(lx) in enumerate([body_cx-body_rx*0.55, body_cx-body_rx*0.2, body_cx+body_rx*0.25, body_cx+body_rx*0.6]):
        legs |= ellipse_mask(None,None,body_cy+body_ry*0.7,lx, body_ry*0.65, 2.2*size)
    # head + muzzle
    head = ellipse_mask(None,None,hy,hx,hr,hr)
    if kind=='dog':
        mz = ellipse_mask(None,None,hy+hr*0.45,hx-2, hr*0.55, hr*0.75)
    else:
        mz = ellipse_mask(None,None,hy+hr*0.5,hx, hr*0.4, hr*0.45)
    head = head | mz
    # ears
    ears = np.zeros((H,H),bool)
    if ear=='drop':
        for sd in (-1,1):
            ears |= ellipse_mask(None,None,hy+hr*0.35, hx+sd*hr*1.05, hr*1.1, hr*0.5)
    elif ear=='tri':
        for sd in (-1,1):
            yy,xx = np.mgrid[0:H,0:H]
            # triangle from (hx+sd*0.55hr, hy-0.4hr) up to (hx+sd*1.0hr, hy-1.35hr)
            p1x,p1y = hx+sd*hr*0.5, hy-hr*0.25
            p2x,p2y = hx+sd*hr*1.05, hy-hr*1.5
            p3x,p3y = hx+sd*hr*0.35, hy-hr*1.35
            def inside(px,py):
                d = (p2x-p1x)*(py-p1y)-(p2y-p1y)*(px-p1x)
                d2= (p3x-p2x)*(py-p2y)-(p3y-p2y)*(px-p2x)
                d3= (p1x-p3x)*(py-p3y)-(p1y-p3y)*(px-p3x)
                neg = (d<0)|(d2<0)|(d3<0); pos=(d>0)|(d2>0)|(d3>0)
                return ~(neg.any()&pos.any())
            ears |= inside(xx,yy)
    elif ear=='cat':
        for sd in (-1,1):
            yy,xx = np.mgrid[0:H,0:H]
            cx0 = hx+sd*hr*0.55; ty = hy-hr*1.7
            tri = (np.abs(xx-cx0)/ (hr*0.42*(1-(yy-ty)/(hy-ty+1e-9))*0+1) <= hr*0.45) & \
                   (yy<=hy-hr*0.35) & (yy>=ty) & (np.abs(xx-cx0) <= hr*0.45*(hy-yy)/(hy-ty+1e-9)+0.5)
            ears |= tri
    elif ear=='round':
        for sd in (-1,1):
            ears |= ellipse_mask(None,None,hy-hr*0.2, hx+sd*hr*0.95, hr*0.55, hr*0.5)
    # tail
    tail_m = np.zeros((H,H),bool)
    if tail=='curl':
        yy,xx=np.mgrid[0:H,0:H]
        t = np.linspace(0,1,80)
        for a,b in zip(t[:-1],t[1:]):
            ty = body_cy-body_ry*0.8 - np.sin(a*np.pi)*8*size*1.2
            tx = body_cx+body_rx*0.9 + a*4*size
            tail_m |= ellipse_mask(None,None,ty,tx, 2.2*size,2.2*size)
    else:
        tail_m |= ellipse_mask(None,None,body_cy-2, body_cx+body_rx*1.05, 7*size, 1.8*size)
    animal = body|legs|head|ears|tail_m
    # coat
    img = fur(rng, animal, base, coat_len)
    if head_col is not None:
        img[head] = np.array(head_col)*(1+0.0)
    # markings
    yy,xx = np.mgrid[0:H,0:H]
    if saddle is not None:
        img[body & (yy<body_cy+2) & (np.abs(xx-body_cx)<body_rx*0.95)] = saddle
        img[head & (xx>hx+hr*0.2)] = saddle
    if tan is not None:
        img[head] = tan
        img[legs] = tan
        img[body & (yy>body_cy+2)] = tan
    if white_parts is not None:
        w = np.zeros((H,H),bool)
        w |= (legs & (yy>body_cy+body_ry*0.35))
        w |= body & (yy>body_cy+2)
        w |= head & (((yy-hy-hr*0.35)**2 + ((xx-hx)/1.5)**2) <= (hr*0.75)**2)
        img[w] = white_parts
    if patches is not None:
        for (py,px,pr,col) in patches:
            pm = ((yy-py)**2+(xx-px)**2) <= pr**2
            img[pm & animal] = col
    if point is not None:
        img[ears] = point
        img[mz] = point
        # eye mask
        em = head & (((yy-hy)**2 + ((xx-hx)*1.2)**2) <= (hr*0.8)**2) & (yy<hy+hr*0.5)
        img[em] = point
        # paws
        img[legs & (yy>body_cy+body_ry*0.75)] = point
        img[tail_m] = point
    if gloves:
        img[legs & (yy>body_cy+body_ry*0.8)] = (250,250,248)
    if urajiro is not None:
        u = np.zeros((H,H),bool)
        u |= head & (((yy-hy)**2+((xx-hx)/1.4)**2)<=(hr*0.85)**2) & (yy>hy-hr*0.1)
        u |= body & (yy>body_cy-1)
        u |= legs & (yy>body_cy+body_ry*0.3)
        img[u] = urajiro
    if ticking is not None:
        t = (smooth_noise(rng,1.2) > 0.9)
        img[t & animal] = ticking
    if blaze:
        img[head & (np.abs(xx-hx)<hr*0.28) & (yy<hy+hr*0.6)] = (250,250,248)
    bg = scene(rng)
    bg[animal] = img[animal]
    # eyes/nose
    for sd in (-1,1):
        ey, ex = int((hy-hr*0.1)*S4/1), int((hx+sd*hr*0.45)*S4/1)
        ey,ex = int(hy-hr*0.1), int(hx+sd*hr*0.45)
        r = max(2,int(hr*0.16*S4*0.9))
        yy2,xx2 = np.mgrid[max(0,ey-r):ey+r,max(0,ex-r):ex+r]
        d2 = (yy2-ey)**2+(xx2-ex)**2
        bg[yy2,xx2][d2<=r*r] = np.array(eye_col)
    ny,nx = int(hy+hr*0.75), int(hx)
    r = max(2,int(hr*0.14*S4*0.9))
    bg[max(0,ny-r):ny+r, max(0,nx-r):nx+r] = (25,20,18)
    return down(bg)

def to_x(p):
    return (np.clip(p,0,255)*4.0/255.0 - 2.0)

specs = {
0: dict(kind='dog',size=1.0,ear='drop',coat_len=0.1,base=(240,238,235),
        patches=[(18*S4/4,26*S4/4,10*S4/4,(155,95,55)),(24*S4/4,40*S4/4,9*S4/4,(150,90,52))],
        blaze=True,big=True,tail='curl'),                                    # Am Bulldog
1: dict(kind='dog',size=1.0,ear='round' if False else 'drop',coat_len=0.08,base=(165,115,70),
        white_parts=(245,243,240),tail='curl'),                              # APBT fawn+white chest
2: dict(kind='dog',size=1.0,ear='drop',coat_len=0.1,base=(168,112,58),
        saddle=(48,44,42),tan=(160,105,55),white_parts=(246,244,240),tail='curl'),# Beagle
3: dict(kind='cat',size=1.05,ear='cat',coat_len=0.35,base=(235,225,205),
        point=(88,72,58),gloves=True,eye_col=(105,150,205)),                 # Birman
4: dict(kind='dog',size=1.0,ear='drop',coat_len=0.3,base=(248,246,242),
        ticking=(200,120,55),tail='curl'),                                   # English Setter belton
5: dict(kind='dog',size=0.75,ear='drop',coat_len=0.5,base=(238,228,205),tail='curl'),# Havanese
6: dict(kind='dog',size=0.62,ear='tri',coat_len=0.6,base=(230,160,85),tail='curl'),# Pomeranian
7: dict(kind='cat',size=1.15,ear='cat',coat_len=0.4,base=(240,233,222),
        point=(100,82,66),eye_col=(105,150,205)),                            # Ragdoll
8: dict(kind='dog',size=1.3,ear='drop',coat_len=0.15,base=(250,250,248),
        patches=[(18*S4/4,25*S4/4,11*S4/4,(158,62,44)),(22*S4/4,41*S4/4,10*S4/4,(150,60,42))],
        big=True,tail='curl'),                                                # Saint Bernard
9: dict(kind='dog',size=0.85,ear='tri',coat_len=0.25,base=(205,125,55),
        urajiro=(246,238,220),tail='curl'),                                   # Shiba
10: dict(kind='cat',size=0.95,ear='cat',coat_len=0.08,base=(225,210,180),
        point=(55,46,40),eye_col=(105,150,205)),                             # Siamese
11: dict(kind='dog',size=0.9,ear='drop',coat_len=0.4,base=(208,178,128),tail='curl'),# Wheaten
}
X = []
for j in range(12):
    im = draw_animal(np.random.default_rng(100+j), **specs[j])
    X.append(to_x(im).reshape(3,64,64).ravel())
X = np.array(X)
np.save('/work/in_real1.npy', X)
print("saved", X.shape, X.min(), X.max())
