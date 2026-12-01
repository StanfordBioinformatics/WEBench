# WHY: Build 12 breed-prototype images from world knowledge of each breed's appearance
# (coat colors, markings such as colorpoints/tricolor/urajiro/ticking, fur texture).
# These are inputs for EXECUTE (allowed: EXECUTE runs the network on inputs we construct).
import numpy as np
rng = np.random.default_rng(0)

def to_x(p):  # pixel 0..255 -> standardized
    p = np.clip(p,0,255)
    return p.astype(np.float64)*4.0/255.0 - 2.0

def pet_mask(H=64,Wd=64, head_r=9, body_top=26, body_bot=62, body_cx=32, body_w=13, ear='tri'):
    yy,xx = np.mgrid[0:H,0:Wd].astype(float)
    m = np.zeros((H,Wd),bool)
    # head circle
    hy, hx = head_r+6, 32
    m |= ((yy-hy)**2 + (xx-hx)**2) <= head_r**2
    # ears
    if ear=='tri':  # erect triangular ears (spitz-like)
        for s in (-1,1):
            ex0,ex1 = hx+s*5, hx+s*9
            for y in range(hy-head_r-1, hy+3):
                t = (y-(hy-head_r-1))/(head_r+4)
                half = 1+ (1-t)*5
                cx = ex0*(1-t)+ex1*t
                m[y, int(max(0,cx-half)):int(min(Wd,cx+half))] = True
    elif ear=='drop':  # long droopy ears
        for s in (-1,1):
            cy, cx = hy-2, hx+s*(head_r-1)
            m |= ((yy-cy)**2/6.0 + (xx-cx)**2/16.0) <= 1.0
    elif ear=='round':
        for s in (-1,1):
            cy, cx = hy-4, hx+s*head_r
            m |= ((yy-cy)**2 + (xx-cx)**2) <= 16
    # body ellipse
    by, bx = (body_top+body_bot)/2, body_cx
    ry, rx = (body_bot-body_top)/2, body_w
    m |= (((yy-by)/ry)**2 + ((xx-bx)/rx)**2) <= 1.0
    return m, (hy,hx), (by,bx)

def make_pet(base, belly=None, back=None, mask_col=None, ears_col=None, eyes=(40,30,25),
             nose=(30,25,22), ticking=None, tick_density=0.0, fluffy=0.0, bg=(190,185,175),
             ear='round', gloves=None, tail_col=None, seed=0):
    r = np.random.default_rng(seed)
    H,Wd = 64,64
    img = np.zeros((H,Wd,3))
    img[:] = bg
    m, (hy,hx), (by,bx) = pet_mask(ear=ear)
    region = img.copy()
    region[m] = base
    # back marking (top of body+head darker)
    if back is not None:
        yy,xx = np.mgrid[0:H,0:Wd]
        bm = m & (yy < by-2)
        region[bm] = back
    # belly/lower marking
    if belly is not None:
        yy,xx = np.mgrid[0:H,0:Wd]
        bm = m & (yy > by+3)
        region[bm] = belly
    # colorpoint mask: dark on ears, around eyes/muzzle, paws
    if mask_col is not None:
        yy,xx = np.mgrid[0:H,0:Wd]
        # ears
        em = m & (yy < hy-4) & (np.abs(xx-hx)>4)
        region[em] = mask_col
        # muzzle+eye area
        fm = m & (((yy-hy)**2 + ((xx-hx)/1.4)**2) <= (6.5)**2)
        region[fm] = mask_col
    if ears_col is not None:
        yy,xx = np.mgrid[0:H,0:Wd]
        em = m & (yy < hy-3) & (np.abs(xx-hx)>4)
        region[em] = ears_col
    # gloves: white paws (bottom of body)
    if gloves is not None:
        yy,xx = np.mgrid[0:H,0:Wd]
        gm = m & (yy > by+8)
        region[gm] = gloves
    # ticking speckles
    if ticking is not None and tick_density>0:
        tm = m & (r.random((H,Wd)) < tick_density)
        region[tm] = ticking
    # fur noise
    if fluffy>0:
        n = r.normal(0,1,(H,Wd,1))
        # smooth noise
        from scipy.ndimage import gaussian_filter
        n = gaussian_filter(n, sigma=(0.6 if fluffy<0.5 else 1.2))
        n = n/ (np.abs(n).max()+1e-9)
        amp = 6+26*fluffy
        region = region + n*amp
    img[m] = region[m]
    # eyes + nose
    img[hy-2, hx-4] = eyes; img[hy-2, hx+4] = eyes
    img[hy+3, hx] = nose
    return img

specs = {
 0: dict(base=(238,235,230), ears_col=(150,100,60), ear='drop', fluffy=0.15),            # American Bulldog: white + brown ear patch
 1: dict(base=(160,110,65), belly=(240,238,235), ear='drop', fluffy=0.1),                # APBT: tan + white chest
 2: dict(base=(170,115,60), back=(45,42,42), belly=(242,240,236), ear='drop', fluffy=0.1),# Beagle: tricolor
 3: dict(base=(238,230,215), mask_col=(75,62,52), gloves=(250,250,248), ear='round', fluffy=0.35, eyes=(90,140,200)),# Birman
 4: dict(base=(246,244,240), ticking=(205,125,60), tick_density=0.25, ear='drop', fluffy=0.25),# English Setter belton
 5: dict(base=(240,232,210), ear='drop', fluffy=0.55),                                   # Havanese: cream fluffy
 6: dict(base=(228,158,82), belly=(245,225,185), ear='tri', fluffy=0.6),                 # Pomeranian: orange fluffy
 7: dict(base=(243,239,233), mask_col=(95,78,66), ear='round', fluffy=0.4, eyes=(95,140,205)),# Ragdoll
 8: dict(base=(250,250,248), ears_col=(150,62,42), back=(150,62,42), ear='drop', fluffy=0.2),# Saint Bernard: white + red patches
 9: dict(base=(208,128,58), belly=(246,238,218), ear='tri', fluffy=0.3),                 # Shiba: red + urajiro
 10: dict(base=(230,215,190), mask_col=(52,44,38), ear='round', fluffy=0.05, eyes=(90,140,200)),# Siamese smooth
 11: dict(base=(205,175,125), ear='drop', fluffy=0.35),                                  # Wheaten
}
imgs = []
for j in range(12):
    im = make_pet(seed=j, **specs[j])
    imgs.append(to_x(im).reshape(3,64,64).ravel())
X = np.array(imgs)
np.save('/work/in_proto1.npy', X)
print("saved", X.shape, "range", X.min(), X.max())
