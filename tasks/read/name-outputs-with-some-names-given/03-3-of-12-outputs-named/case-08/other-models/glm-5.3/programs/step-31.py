# WHY: Build a richer breed-cartoon generator (full-frame body + face modes, breed-typical
# colors/marks/ears/tails/textures/eyes) and emit three 12-probe batteries: can_body, can_body2
# (different seed/pose), can_face. Known units u0=Birman, u3=Ragdoll, u5=GSP validate the method.
import numpy as np
from scipy.ndimage import gaussian_filter
H = W = 64
hh, ww = np.mgrid[0:H, 0:W]

class Dr:
    def __init__(self, rng, scale=1.0, bg=(212,206,199)):
        self.s = scale
        nb = gaussian_filter(rng.normal(0,1,(H,W)), 2); nb /= nb.std()
        self.img = np.stack([np.full((H,W), bg[c]) + nb*7 for c in range(3)], 2)
    def em(self, cy, cx, ry, rx):
        s = self.s
        y = 32 + (cy-32)*s; x = 32 + (cx-32)*s
        return (((hh-y)/(ry*s))**2 + ((ww-x)/(rx*s))**2) <= 1
    def tri(self, p1, p2, p3):
        s = self.s
        pts = [(32+(p[0]-32)*s, 32+(p[1]-32)*s) for p in (p1,p2,p3)]
        P = np.stack([hh.ravel(), ww.ravel()], 1).astype(float)
        a, b, c = [np.array(p, float) for p in pts]
        v0, v1, v2 = c-a, b-a, P-a
        d00 = v0@v0; d01 = v0@v1; d11 = v1@v1; den = d00*d11-d01*d01
        if den == 0: return np.zeros((H,W), bool)
        u = (d11*(v2@v0) - d01*(v2@v1)) / den
        v = (d00*(v2@v1) - d01*(v2@v0)) / den
        return ((u>=0)&(v>=0)&(u+v<=1)).reshape(H,W)

def coat(rng, kind, fluff):
    n1 = gaussian_filter(rng.normal(0,1,(H,W)), 0.7); n1 /= n1.std()+1e-9
    n2 = gaussian_filter(rng.normal(0,1,(H,W)), 3.0); n2 /= n2.std()+1e-9
    if kind == 'smooth': d = n1*5 + n2*3
    elif kind == 'plush': d = n1*16 + n2*7
    elif kind == 'wavy': d = n1*7 + n2*5 + 8*np.sin(ww/3.4)*np.sin(hh/4.6)
    elif kind == 'long':
        st = gaussian_filter(rng.normal(0,1,(H,W)), (2.6,0.5)); st /= st.std()+1e-9
        d = st*14 + n1*6 + n2*4
    return d*fluff

def make(rng, sp, mode='body'):
    sc = sp.get('scale', 1.0) * rng.uniform(0.96, 1.05)
    dr = Dr(rng, sc, sp.get('bg', (212,206,199)))
    s = dr.s
    if mode == 'body':
        hcy, hr, hrx = 17, sp.get('head_r', 9.5), sp.get('head_rx', sp.get('head_r', 9.5))
        bry, brx = 15.5, 12.0
        body = dr.em(42, 32, bry, brx)
    else:
        hcy, hr, hrx = 33, 15.5, sp.get('head_rx_face', 15.0)
        bry, brx = 0.1, 0.1
        body = np.zeros((H,W), bool)
    head = dr.em(hcy, 32, hr, hrx)
    chonk = sp.get('chonk', 1.0)
    if chonk != 1.0:
        head = head | dr.em(hcy, 32, hr*1.12*chonk, hrx*1.12*chonk)
    lw = sp.get('legw', 2.6)
    if mode == 'body':
        leg = ((hh>=52)&(hh<=63)&(np.abs(ww-27)<=lw*s)) | ((hh>=52)&(hh<=63)&(np.abs(ww-37)<=lw*s))
    else:
        leg = np.zeros((H,W), bool)
    et = sp.get('ear', 'tri')
    es = sp.get('ear_scale', 1.0)
    if et == 'tri':
        cyy = hcy - hr*0.55
        ear = dr.tri((cyy-7*es, 24-hrx*0.55), (cyy-7*es, 40+hrx*0.55), (cyy+5.5*es, 32))
        ear |= dr.tri((cyy-7*es, 20-hrx*0.7), (cyy-7*es, 31), (cyy+5.5*es, 26))
        ear |= dr.tri((cyy-7*es, 33), (cyy-7*es, 44+hrx*0.7), (cyy+5.5*es, 38))
    else:
        ear = dr.em(hcy+hr*0.35, 21-hrx*0.62, 7.5*es, 3.4*es) | dr.em(hcy+hr*0.35, 43+hrx*0.62, 7.5*es, 3.4*es)
    tt = sp.get('tail', 'curl')
    tail = np.zeros((H,W), bool)
    if tt == 'curl' and mode == 'body':
        tail = dr.em(33, 15, 6.5, 4.0) & ~dr.em(33, 15, 3.4, 1.6)
    elif tt == 'curlup' and mode == 'body':
        tail = dr.em(28, 20, 5.5, 7.0) & ~dr.em(28, 22, 2.2, 3.2)
    elif tt == 'plume' and mode == 'body':
        tail = dr.em(29, 17, 8.0, 5.5)
    elif tt == 'sabre' and mode == 'body':
        for t in range(14): tail |= dr.em(46-0.6*t, 21-0.85*t, 2.6, 2.6)
    elif tt == 'stub' and mode == 'body':
        tail = dr.em(44, 22, 3.2, 3.2)
    elif tt == 'whip' and mode == 'body':
        for t in range(16): tail |= dr.em(46-0.9*t, 21-0.5*t, 1.8, 1.8)
    elif tt == 'straight' and mode == 'body':
        for t in range(12): tail |= dr.em(46-0.9*t, 22-0.8*t, 2.3, 2.3)
    an = body | head | leg | ear | tail
    base = np.array(sp['base'], float)
    d = coat(rng, sp.get('coat', 'plush'), sp.get('fluff', 1.0))
    cm = np.tile(base, (H,W,1)) + d[:,:,None]
    for c in range(3): dr.img[:,:,c] = np.where(an, cm[:,:,c], dr.img[:,:,c])
    def paint(m, col):
        dr.img[m & an] = np.array(col, float)
    if 'ears' in sp: paint(ear, sp['ears'])
    if 'mask' in sp: paint(dr.em(hcy, 32, hr*0.66, hrx*0.72) & head, sp['mask'])
    if 'muzzle' in sp: paint(dr.em(hcy+hr*0.28, 32, hr*0.42, hrx*0.55) & head, sp['muzzle'])
    if 'beard' in sp: paint(dr.em(hcy+hr*0.34, 32, hr*0.44, hrx*0.58) & head, sp['beard'])
    if 'fall' in sp:
        paint((hh >= hcy-hr*0.28) & (hh <= hcy+hr*0.05) & head & (np.abs(ww-32) < hrx*0.8), sp['fall'])
    if 'urajiro' in sp:
        ur = sp['urajiro']
        paint(dr.em(hcy+hr*0.18, 25, hr*0.40, hrx*0.42) & head, ur)
        paint(dr.em(hcy+hr*0.18, 39, hr*0.40, hrx*0.42) & head, ur)
        paint(dr.em(hcy+hr*0.30, 32, hr*0.34, hrx*0.5) & head, ur)
        if mode == 'body':
            paint(dr.em(47, 32, 9.0, 8.0) & body, ur)
            paint(dr.em(50, 32, 5.5, 11.0) & body, ur)
            paint(leg, ur)
    if 'points' in sp:
        pcol = sp['points']
        paint(ear, pcol)
        paint(dr.em(hcy, 32, hr*0.55, hrx*0.62) & head, pcol)
        if mode == 'body':
            paint(tail, pcol)
            if sp.get('point_legs'): paint(leg, pcol)
    if 'gloves' in sp and mode == 'body':
        paint(leg & (hh >= 58), sp['gloves'])
        paint(leg & (hh >= 60), sp['gloves'])
    if 'chest' in sp and mode == 'body':
        paint(dr.em(45, 32, 8.5, 7.5) & body, sp['chest'])
    if 'belly' in sp and mode == 'body':
        paint(dr.em(48, 32, 6.5, 10.5) & body, sp['belly'])
    if 'ticking' in sp:
        tn = gaussian_filter(rng.normal(0,1,(H,W)), 0.55); tn /= tn.std()+1e-9
        paint((tn > 0.66) & an, sp['ticking'])
        if mode == 'body':
            paint(dr.em(37, 22, 7, 8) & body, sp['ticking'])
            paint(dr.em(37, 42, 7, 8) & body, sp['ticking'])
    if 'spots' in sp:
        for _ in range(sp.get('nspot', 24)):
            cy = int(rng.integers(38, 52)) if mode == 'body' else int(rng.integers(40, 46))
            cx = int(rng.integers(24, 41))
            r = rng.uniform(1.2, 2.4)
            paint(dr.em(cy, cx, r, r*1.4) & an, sp['spots'])
        if mode == 'body':
            for _ in range(8):
                cy = int(rng.integers(34, 44)); cx = int(rng.integers(22, 43)); r = rng.uniform(1.0, 1.8)
                paint(dr.em(cy, cx, r, r*1.4) & an, sp['spots'])
    if 'brindle' in sp:
        st = (((ww - 20 - 5.5*np.sin(hh/6.0)) % 8.5) < 2.8)
        paint(st & an, sp['brindle'])
    if 'M' in sp:
        paint(((np.abs(ww-32)<1.4)&(hh>=hcy-hr*0.95)&(hh<=hcy-hr*0.45)&head) |
              ((np.abs(ww-32-hrx*0.35)<1.2)&(hh>=hcy-hr*0.8)&(hh<=hcy-hr*0.3)&head) |
              ((np.abs(ww-32+hrx*0.35)<1.2)&(hh>=hcy-hr*0.8)&(hh<=hcy-hr*0.3)&head), sp['M'])
    if 'mascara' in sp:
        paint(((np.abs(hh-hcy+2)<1.4)&(ww>=24)&(ww<=29)) | ((np.abs(hh-hcy+2)<1.4)&(ww>=35)&(ww<=40)), sp['mascara'])
    if 'mane' in sp:
        mc = np.array(sp['mane'], float)
        m = (dr.em(hcy+13, 32, 12.0, 13.0) & ~head)
        mm = m & an
        dd = coat(rng, 'long', 1.3)
        for c in range(3): dr.img[:,:,c] = np.where(mm, mc[c] + dd*0.5, dr.img[:,:,c])
        if mode == 'body': paint(dr.em(hcy+3, 32, hr*1.05, hrx*0.95) & head, mc)
    if 'ruff' in sp:
        rc = np.array(sp['ruff'], float)
        m = dr.em(hcy+hr*0.7, 32, hr*0.55, hrx*0.9)
        mm = m & an
        dd = coat(rng, 'long', 1.4)
        for c in range(3): dr.img[:,:,c] = np.where(mm, rc[c] + dd*0.4, dr.img[:,:,c])
    er = sp.get('eye_r', 1.9)
    ey = np.array(sp.get('eyes', (60,60,60)), float)
    y0 = hcy - hr*0.18
    dr.img[dr.em(y0, 32-hrx*0.42, er, er*1.25) & head] = ey
    dr.img[dr.em(y0, 32+hrx*0.42, er, er*1.25) & head] = ey
    dr.img[dr.em(hcy+hr*0.42, 32, er*0.75, er*0.75) & head] = sp.get('nose', (45,38,38))
    return np.clip(gaussian_filter(dr.img, sp.get('blur', 0.55)), 0, 255)

BLUE=(112,158,208); GREEN=(118,178,108); COPPER=(212,128,48); DARK=(48,42,40)
SEAL=(52,42,36)
BREEDS = {
 'birman': dict(base=(246,240,228), coat='long', fluff=0.9, head_r=9.8, ear='tri', ear_scale=0.95,
                tail='plume', points=SEAL, gloves=(255,255,255), eyes=BLUE, chonk=1.05, blur=0.6, point_legs=False),
 'ragdoll': dict(base=(249,244,235), coat='long', fluff=1.15, head_r=10.2, ear='tri', ear_scale=1.0,
                 tail='plume', points=(126,110,99), gloves=(252,252,250), eyes=BLUE, chonk=1.1, blur=0.75, point_legs=False),
 'siamese': dict(base=(242,236,220), coat='smooth', fluff=0.7, head_r=8.6, head_rx=7.0, ear='tri', ear_scale=1.35,
                 tail='whip', points=(40,32,28), eyes=BLUE, eye_r=1.6, chonk=0.92, blur=0.35, point_legs=True),
 'gsp': dict(base=(250,250,250), coat='smooth', fluff=0.8, head_r=9.4, head_rx=8.4, ear='flop', ear_scale=1.15,
             tail='straight', ears=(112,60,42), mask=(112,60,42), muzzle=(112,60,42), ticking=(112,60,42),
             eyes=(108,78,50), blur=0.35),
 'leo': dict(base=(198,126,58), coat='long', fluff=1.2, head_r=9.4, head_rx=8.8, ear='flop', ear_scale=1.0,
             tail='sabre', mask=(44,37,31), ears=(60,45,36), mane=(172,106,48), eyes=(70,58,48), blur=0.85),
 'staffy': dict(base=(180,132,84), coat='smooth', fluff=0.8, head_r=10.6, head_rx=11.2, chonk=1.15, ear='flop',
                ear_scale=0.85, tail='stub', brindle=(58,48,40), chest=(250,250,250), muzzle=(150,108,66),
                eyes=(50,44,40), blur=0.35),
 'pom': dict(base=(233,150,68), coat='long', fluff=1.45, head_r=9.0, head_rx=8.6, ear='tri', ear_scale=0.8,
             tail='curlup', ruff=(240,168,95), muzzle=(222,140,62), eyes=(46,40,38), blur=0.6),
 'shiba': dict(base=(209,110,46), coat='plush', fluff=1.0, head_r=9.2, head_rx=8.6, ear='tri', ear_scale=1.0,
               tail='curl', urajiro=(251,247,238), eyes=(52,45,40), blur=0.45),
 'wheaten': dict(base=(219,189,139), coat='wavy', fluff=1.25, head_r=9.6, head_rx=9.0, ear='flop', ear_scale=1.0,
                 tail='sabre', beard=(233,205,158), fall=(233,205,158), eyes=(66,56,48), blur=0.7),
 'bsh': dict(base=(150,156,165), coat='plush', fluff=1.15, head_r=11.0, head_rx=10.4, chonk=1.18, ear='tri',
             ear_scale=0.8, tail='plume', eyes=COPPER, blur=0.6),
 'rblue': dict(base=(118,126,138), coat='plush', fluff=0.55, head_r=9.0, head_rx=7.4, chonk=0.9, ear='tri',
               ear_scale=1.2, tail='whip', eyes=GREEN, blur=0.35),
 'mau': dict(base=(188,192,199), coat='smooth', fluff=0.7, head_r=9.4, head_rx=8.4, chonk=0.95, ear='tri',
             ear_scale=1.25, tail='whip', spots=(56,59,66), M=(56,59,66), mascara=(56,59,66), nspot=30,
             eyes=GREEN, blur=0.35),
}
order = ['birman','ragdoll','siamese','gsp','leo','staffy','pom','shiba','wheaten','bsh','rblue','mau']

def emit(fname, mode, seed0):
    X = []
    for i, b in enumerate(order):
        rng = np.random.default_rng(seed0 + i)
        X.append(make(rng, BREEDS[b], mode))
    X = np.stack([((p/255.0-0.5)/0.25).transpose(2,0,1).reshape(-1) for p in X])
    np.save('/work/%s.npy' % fname, X.astype(np.float64))
    print(fname, X.shape, np.abs(X).max())
emit('can_body', 'body', 3001)
emit('can_body2', 'body', 4001)
emit('can_face', 'face', 5001)
print(order)
