# WHY: write a reusable procedural renderer (/work/render.py) that draws synthetic "pet photos" (background + animal with breed-typical colours, fur texture, ears, face, markings) so probes for EXECUTE are constructed from world knowledge only; preview a few as ASCII to verify geometry. No network is run here.
code = r'''
import numpy as np

SS = 3
N = 64*SS
_yy, _xx = np.mgrid[0:N, 0:N]
YY = (_yy + 0.5)/N
XX = (_xx + 0.5)/N
_fy = np.fft.fftfreq(N)[:, None]*N
_fx = np.fft.fftfreq(N)[None, :]*N
_F = np.sqrt(_fx*_fx+_fy*_fy); _F[0, 0] = 1.0

def noise(rng, beta=2.0, aniso=None):
    amp = 1.0/_F**(beta/2.0)
    if aniso is not None:
        cx, cy = aniso
        amp = amp*np.exp(-0.5*((_fx/cx)**2 + (_fy/cy)**2))
    spec = (rng.normal(size=(N, N)) + 1j*rng.normal(size=(N, N)))*amp
    spec[0, 0] = 0
    z = np.fft.ifft2(spec).real
    return (z - z.mean())/(z.std()+1e-9)

def bandnoise(rng, f0, bw):
    amp = np.exp(-0.5*((_F-f0)/bw)**2)
    spec = (rng.normal(size=(N, N)) + 1j*rng.normal(size=(N, N)))*amp
    spec[0, 0] = 0
    z = np.fft.ifft2(spec).real
    return (z - z.mean())/(z.std()+1e-9)

def C(rgb):
    return np.asarray(rgb, float)/255.0

class Tf:
    def __init__(self, s=1.0, ox=0.0, oy=0.0, flip=False):
        self.s = s; self.ox = ox; self.oy = oy; self.flip = flip
    def pt(self, x, y):
        if self.flip:
            x = 1.0-x
        return (0.5 + self.s*(x-0.5) + self.ox, 0.55 + self.s*(y-0.55) + self.oy)

def ell(tf, cx, cy, rx, ry, ang=0.0, wob=None, wamp=0.0, soft=0.03):
    cx, cy = tf.pt(cx, cy)
    if tf.flip:
        ang = -ang
    rx = rx*tf.s; ry = ry*tf.s
    dx = XX-cx; dy = YY-cy
    c, s = np.cos(ang), np.sin(ang)
    u = (dx*c+dy*s)/rx; v = (-dx*s+dy*c)/ry
    d = np.sqrt(u*u+v*v)
    if wob is not None and wamp > 0:
        d = d + wamp*wob
    return np.clip((1.0-d)/soft+0.5, 0.0, 1.0)

def tri(tf, p1, p2, p3):
    p1 = tf.pt(*p1); p2 = tf.pt(*p2); p3 = tf.pt(*p3)
    def side(a, b):
        return (XX-a[0])*(b[1]-a[1]) - (YY-a[1])*(b[0]-a[0])
    s1 = side(p1, p2); s2 = side(p2, p3); s3 = side(p3, p1)
    return (((s1 >= 0) & (s2 >= 0) & (s3 >= 0)) | ((s1 <= 0) & (s2 <= 0) & (s3 <= 0))).astype(float)

def rect(tf, x0, y0, x1, y1):
    a = tf.pt(x0, y0); b = tf.pt(x1, y1)
    xa, xb = min(a[0], b[0]), max(a[0], b[0]); ya, yb = min(a[1], b[1]), max(a[1], b[1])
    return ((XX >= xa) & (XX <= xb) & (YY >= ya) & (YY <= yb)).astype(float)

def comp(img, mask, color):
    m = mask[..., None]
    return img*(1-m) + color*m

def bg_make(kind, rng):
    if kind == 'grass':
        g = np.array([rng.uniform(75, 110), rng.uniform(120, 150), rng.uniform(45, 75)])/255
        n = 0.6*noise(rng, 2.0)+0.5*noise(rng, 0.7)
        img = g[None, None, :]*(1+0.16*n[..., None])
        h = rng.uniform(0.12, 0.3)
        top = np.array([rng.uniform(40, 70), rng.uniform(75, 100), rng.uniform(35, 60)])/255
        t = top[None, None, :]*(1+0.25*noise(rng, 1.5)[..., None])
        m = np.clip((h-YY)/0.04+0.5, 0, 1)[..., None]
        img = img*(1-m)+t*m
    elif kind == 'indoor':
        walls = [(205, 195, 175), (222, 216, 205), (180, 170, 150), (190, 200, 205)]
        floors = [(150, 115, 80), (120, 90, 65), (170, 160, 150), (140, 130, 120), (185, 165, 135)]
        wall = np.array(walls[rng.integers(len(walls))])/255.
        floor = np.array(floors[rng.integers(len(floors))])/255.
        h = rng.uniform(0.3, 0.55)
        m = np.clip((YY-h)/0.02+0.5, 0, 1)[..., None]
        a = wall[None, None, :]*(1+0.05*noise(rng, 2.0)[..., None])
        b = floor[None, None, :]*(1+0.08*noise(rng, 1.5, aniso=(60, 8))[..., None])
        img = a*(1-m)+b*m
    elif kind == 'snow':
        c = np.array([rng.uniform(215, 235), rng.uniform(222, 240), rng.uniform(235, 250)])/255
        img = c[None, None, :]*(1+0.06*noise(rng, 2.2)[..., None])
        h = rng.uniform(0.0, 0.2)
        top = np.array([70, 80, 75])/255.
        t = top[None, None, :]*(1+0.3*noise(rng, 1.2)[..., None])
        m = np.clip((h-YY)/0.04+0.5, 0, 1)[..., None]
        img = img*(1-m)+t*m
    elif kind == 'sofa':
        cols = [(120, 40, 40), (60, 70, 110), (110, 100, 95), (170, 150, 120), (90, 60, 45), (60, 90, 70)]
        c = np.array(cols[rng.integers(len(cols))])/255.
        img = c[None, None, :]*(1+0.12*noise(rng, 2.4)[..., None]+0.04*noise(rng, 0.5)[..., None])
    elif kind == 'water':
        c = np.array([rng.uniform(60, 100), rng.uniform(100, 140), rng.uniform(130, 170)])/255
        img = c[None, None, :]*(1+0.15*noise(rng, 1.5, aniso=(60, 10))[..., None])
    elif kind == 'pavement':
        v = rng.uniform(120, 160)
        c = np.array([v, v, v])/255
        img = c[None, None, :]*(1+0.08*noise(rng, 1.0)[..., None])
    else:
        raise ValueError(kind)
    return np.clip(img, 0, 1)

def draw_animal(rng, img, sp, pose, tf):
    kind = sp.get('kind', 'dog')
    fl = sp.get('fluff', 0.05)
    wb = sp.get('wob_beta', 1.0)
    wob = noise(rng, wb); wob2 = noise(rng, wb)
    n1 = noise(rng, 2.2); n2 = noise(rng, 0.6)
    st = sp.get('streak', None)
    n3 = noise(rng, 1.0, aniso=(st if st is not None else (40, 6)))
    pz = bandnoise(rng, sp.get('pat_f', 12), sp.get('pat_f', 12)*0.3)
    pw = noise(rng, 2.5)
    pang = rng.uniform(0, np.pi)
    pt_ = noise(rng, 0.2)
    if st is None:
        mod = 0.6*n1 + 0.45*n2
    else:
        mod = 0.45*n1 + 0.3*n2 + 0.6*n3
    shade = (1.0 + sp.get('shade', 0.15)*(0.5-YY)*2.0)
    def field(rgb, amp):
        return np.clip(C(rgb)[None, None, :]*((1.0+amp*mod)*shade)[..., None], 0, 1)
    amp = sp.get('fur_amp', 0.12)
    coat = field(sp['fur'], amp)
    pat = sp.get('pattern')
    if pat == 'spots':
        m = np.clip((pz - sp.get('pat_thr', 0.7))/0.25, 0, 1)*sp.get('pat_alpha', 0.9)
        coat = comp(coat, m, field(sp['pat_col'], amp))
    elif pat == 'tabby':
        k = sp.get('pat_f', 9)
        ph = 2*np.pi*k*(XX*np.cos(pang)+YY*np.sin(pang) + 0.06*pw)
        m = np.clip((np.sin(ph) - sp.get('pat_thr', 0.2))/0.3, 0, 1)*sp.get('pat_alpha', 0.8)
        coat = comp(coat, m, field(sp['pat_col'], amp))
    elif pat == 'ticked':
        m = np.clip((pt_-0.5)/0.6, 0, 1)*sp.get('pat_alpha', 0.6)
        coat = comp(coat, m, field(sp['pat_col'], amp))
    white = field(sp.get('white_col', (242, 240, 235)), 0.06)
    tan = field(sp.get('tan_col', (178, 108, 58)), 0.10)
    earc = coat if sp.get('ear_col') is None else field(sp['ear_col'], amp)
    muzc = coat if sp.get('muzzle_col') is None else field(sp['muzzle_col'], amp)
    Wh = set(sp.get('white', [])); Tn = set(sp.get('tan', []))
    ears = sp.get('ears', 'erect'); es = sp.get('ear_size', 1.0)
    eyec = C(sp.get('eye_col', (30, 22, 18)))
    nosec = C(sp.get('nose_col', (25, 20, 20)))
    bw = sp.get('chest_w', 1.0)
    L = sp.get('body_len', 1.0); Tk = sp.get('body_thick', 1.0)
    ll = sp.get('leg_len', 0.2); lw = sp.get('leg_w', 0.045)
    tail = sp.get('tail', 'down')

    def sub(x, y, k):
        X, Y = tf.pt(x, y)
        s2 = tf.s*k
        return Tf(s=s2, ox=X-0.5, oy=Y-0.55-s2*(0.42-0.55), flip=False)

    def face(img, ft):
        hrx = sp.get('head_rx', 0.22); hry = sp.get('head_ry', 0.21)
        hc = 0.42
        if ears == 'erect':
            for sg in (-1, 1):
                b1 = (0.5+sg*hrx*0.98, hc-hry*0.35)
                b2 = (0.5+sg*hrx*0.15, hc-hry*0.95)
                ap = (0.5+sg*hrx*(0.75+0.1*es), hc-hry*(0.9+0.75*es))
                img = comp(img, tri(ft, b1, b2, ap), earc)
                if sp.get('inner_ear') is not None:
                    c1 = (0.5+sg*hrx*0.85, hc-hry*0.55); c2 = (0.5+sg*hrx*0.35, hc-hry*0.95)
                    ap2 = (0.5+sg*hrx*(0.72+0.08*es), hc-hry*(0.9+0.5*es))
                    img = comp(img, tri(ft, c1, c2, ap2)*0.8, C(sp['inner_ear']))
        img = comp(img, ell(ft, 0.5, hc, hrx, hry, wob=wob, wamp=fl*0.6), coat)
        if ears == 'floppy':
            for sg in (-1, 1):
                img = comp(img, ell(ft, 0.5+sg*(hrx+0.01), hc+0.05, 0.07*es, 0.16*es, ang=-sg*0.2, wob=wob2, wamp=fl), earc)
        elif ears == 'fold':
            for sg in (-1, 1):
                img = comp(img, tri(ft, (0.5+sg*hrx*0.45, hc-hry*0.9), (0.5+sg*hrx*1.2, hc-hry*0.6), (0.5+sg*hrx*1.0, hc+hry*0.15)), earc)
        if 'cheeks' in Wh:
            for sg in (-1, 1):
                img = comp(img, ell(ft, 0.5+sg*0.12, hc+0.085, 0.09, 0.08), white)
        if sp.get('beard'):
            bc = field(sp['beard_col'], amp) if sp.get('beard_col') is not None else coat
            img = comp(img, ell(ft, 0.5, hc+0.17, 0.12, 0.16, wob=wob2, wamp=fl), bc)
        if kind == 'dog':
            ms = sp.get('muzzle_size', 1.0)
            mz = ell(ft, 0.5, hc+0.095, 0.105*ms, 0.085*ms); ny = hc+0.065; nrx, nry = 0.04, 0.03
            ex, ey, er = 0.095, hc-0.035, sp.get('eye_r', 0.026)
        else:
            mz = ell(ft, 0.5, hc+0.085, 0.07, 0.05); ny = hc+0.06; nrx, nry = 0.022, 0.016
            ex, ey, er = 0.095, hc-0.02, sp.get('eye_r', 0.04)
        if 'muzzle' in Wh:
            img = comp(img, mz, white)
        elif 'muzzle' in Tn:
            img = comp(img, mz, tan)
        elif sp.get('muzzle_col') is not None:
            img = comp(img, mz, muzc)
        if 'brows' in Tn:
            for sg in (-1, 1):
                img = comp(img, ell(ft, 0.5+sg*ex, ey-0.055, 0.025, 0.018), tan)
        for sg in (-1, 1):
            if kind == 'cat':
                img = comp(img, ell(ft, 0.5+sg*ex, ey, er, er*0.8), eyec)
                img = comp(img, ell(ft, 0.5+sg*ex, ey, er*0.3, er*0.75), C((15, 12, 10)))
            else:
                img = comp(img, ell(ft, 0.5+sg*ex, ey, er, er), eyec)
        img = comp(img, ell(ft, 0.5, ny, nrx, nry), nosec)
        if sp.get('smile'):
            img = comp(img, ell(ft, 0.5, hc+0.14, 0.07, 0.012), C((30, 25, 25)))
        if sp.get('tongue'):
            img = comp(img, ell(ft, 0.5, hc+0.175, 0.035, 0.04), C((225, 120, 130)))
        return img

    if pose == 'portrait':
        img = comp(img, ell(tf, 0.5, 1.07, 0.40*bw, 0.50, wob=wob, wamp=fl), coat)
        if 'chest' in Wh:
            img = comp(img, ell(tf, 0.5, 1.0, 0.22*bw, 0.36, wob=wob2, wamp=fl), white)
        if 'chest' in Tn:
            for sg in (-1, 1):
                img = comp(img, ell(tf, 0.5+sg*0.11, 0.86, 0.07, 0.06), tan)
        if sp.get('ruff'):
            rc = white if 'ruff' in Wh else coat
            img = comp(img, ell(tf, 0.5, 0.58, 0.35, 0.33, wob=wob2, wamp=fl*1.3), rc)
        img = face(img, tf)
    elif pose == 'sit':
        for sg in (-1, 1):
            img = comp(img, ell(tf, 0.5+sg*0.17*bw, 0.88, 0.08, 0.10, wob=wob2, wamp=fl), coat)
        img = comp(img, ell(tf, 0.5, 0.70, 0.20*bw, 0.27, wob=wob, wamp=fl), coat)
        if 'chest' in Wh or 'belly' in Wh:
            img = comp(img, ell(tf, 0.5, 0.68, 0.11*bw, 0.21, wob=wob2, wamp=fl), white)
        if 'chest' in Tn:
            for sg in (-1, 1):
                img = comp(img, ell(tf, 0.5+sg*0.06, 0.56, 0.04, 0.035), tan)
        for sg in (-1, 1):
            img = comp(img, ell(tf, 0.5+sg*0.065, 0.84, lw*0.8, 0.15), coat)
            if 'legs' in Tn:
                img = comp(img, ell(tf, 0.5+sg*0.065, 0.90, lw*0.8, 0.08), tan)
            if 'paws' in Wh:
                img = comp(img, ell(tf, 0.5+sg*0.065, 0.955, lw*0.9, 0.035), white)
        if sp.get('ruff'):
            rc = white if 'ruff' in Wh else coat
            img = comp(img, ell(tf, 0.5, 0.45, 0.20, 0.17, wob=wob2, wamp=fl*1.3), rc)
        img = face(img, sub(0.5, 0.30, 0.68))
    elif pose == 'lie':
        if tail == 'bushy':
            img = comp(img, ell(tf, 0.86, 0.74, 0.10, 0.05, wob=wob2, wamp=fl), coat)
        elif tail == 'thin':
            img = comp(img, ell(tf, 0.88, 0.78, 0.10, 0.015), coat)
        elif tail == 'curl':
            img = comp(img, ell(tf, 0.82, 0.58, 0.07, 0.06, wob=wob2, wamp=fl), coat)
        img = comp(img, ell(tf, 0.58, 0.70, 0.30*L, 0.14*Tk, wob=wob, wamp=fl), coat)
        if 'belly' in Wh:
            img = comp(img, ell(tf, 0.55, 0.78, 0.2*L, 0.05), white)
        pc = tan if 'legs' in Tn else (white if 'paws' in Wh else coat)
        img = comp(img, ell(tf, 0.27, 0.84, 0.13, lw*0.8), pc)
        if 'chest' in Wh:
            img = comp(img, ell(tf, 0.33, 0.72, 0.09, 0.11, wob=wob2, wamp=fl), white)
        if sp.get('ruff'):
            rc = white if 'ruff' in Wh else coat
            img = comp(img, ell(tf, 0.33, 0.62, 0.18, 0.16, wob=wob2, wamp=fl*1.3), rc)
        img = face(img, sub(0.31, 0.47, 0.62))
    elif pose == 'side':
        by = 0.55
        xr = 0.5+0.27*L
        if tail == 'curl':
            img = comp(img, ell(tf, xr-0.02, by-0.17*Tk, 0.085, 0.075, wob=wob2, wamp=fl), coat)
        elif tail == 'down':
            img = comp(img, ell(tf, xr+0.03, by+0.09, 0.04, 0.15, ang=-0.25, wob=wob2, wamp=fl), coat)
        elif tail == 'bushy':
            img = comp(img, ell(tf, xr+0.07, by-0.06, 0.06, 0.19, ang=0.6, wob=wob2, wamp=fl), coat)
        elif tail == 'thin':
            img = comp(img, ell(tf, xr+0.09, by-0.04, 0.016, 0.17, ang=0.9), coat)
        elif tail == 'up':
            img = comp(img, ell(tf, xr-0.01, by-0.2*Tk, 0.022, 0.09, ang=0.25), coat)
        legtop = by; legbot = by+0.13*Tk+ll
        for lx in (0.5-0.2*L, 0.5-0.11*L, 0.5+0.13*L, 0.5+0.22*L):
            img = comp(img, rect(tf, lx-lw/2, legtop, lx+lw/2, legbot), coat)
            if 'legs' in Tn:
                img = comp(img, rect(tf, lx-lw/2, legbot-ll*0.6, lx+lw/2, legbot), tan)
            if 'paws' in Wh:
                img = comp(img, rect(tf, lx-lw/2, legbot-ll*0.3, lx+lw/2, legbot), white)
        img = comp(img, ell(tf, 0.5, by, 0.28*L, 0.145*Tk, wob=wob, wamp=fl), coat)
        if 'belly' in Wh:
            img = comp(img, ell(tf, 0.5, by+0.09*Tk, 0.2*L, 0.055*Tk), white)
        hx = 0.5-0.27*L; hy = by-0.21
        hr = sp.get('head_r', 0.10)
        img = comp(img, ell(tf, hx+0.06, hy+0.11, 0.085, 0.15, ang=-0.5, wob=wob2, wamp=fl), coat)
        if 'chest' in Wh:
            img = comp(img, ell(tf, hx+0.05, hy+0.17, 0.045, 0.11, ang=-0.5), white)
        if 'chest' in Tn:
            img = comp(img, ell(tf, hx+0.04, hy+0.2, 0.03, 0.04), tan)
        if sp.get('ruff'):
            rc = white if 'ruff' in Wh else coat
            img = comp(img, ell(tf, hx+0.08, hy+0.12, 0.13, 0.17, ang=-0.4, wob=wob2, wamp=fl*1.3), rc)
        if ears == 'erect':
            img = comp(img, tri(tf, (hx-0.03, hy-hr*0.75), (hx+0.07, hy-hr*0.6), (hx+0.045, hy-hr*(0.95+0.8*es))), earc)
            if kind == 'cat':
                img = comp(img, tri(tf, (hx-0.09, hy-hr*0.4), (hx-0.01, hy-hr*0.85), (hx-0.06, hy-hr*(0.9+0.7*es))), earc)
        img = comp(img, ell(tf, hx, hy, hr, hr*0.95, wob=wob, wamp=fl*0.6), coat)
        if ears == 'floppy':
            img = comp(img, ell(tf, hx+0.05, hy+0.035, 0.042*es, 0.09*es, wob=wob2, wamp=fl), earc)
        elif ears == 'fold':
            img = comp(img, tri(tf, (hx-0.0, hy-hr*0.85), (hx+0.085, hy-hr*0.5), (hx+0.05, hy+0.02)), earc)
        ml = sp.get('muzzle_len', 1.0) * (0.45 if kind == 'cat' else 1.0)
        mcx = hx-hr*0.7-0.03*ml
        mz = ell(tf, mcx, hy+0.03, 0.065*ml, 0.045)
        mcol = white if 'muzzle' in Wh else (tan if 'muzzle' in Tn else muzc)
        img = comp(img, mz, mcol)
        if 'cheeks' in Wh:
            img = comp(img, ell(tf, hx-0.02, hy+0.05, 0.05, 0.04), white)
        if sp.get('beard'):
            bc = field(sp['beard_col'], amp) if sp.get('beard_col') is not None else coat
            img = comp(img, ell(tf, mcx, hy+0.08, 0.06, 0.08, wob=wob2, wamp=fl), bc)
        img = comp(img, ell(tf, mcx-0.06*ml, hy+0.02, 0.02, 0.017), nosec)
        er = 0.016 if kind == 'dog' else 0.02
        img = comp(img, ell(tf, hx-0.035, hy-0.02, er, er), eyec)
        if 'brows' in Tn:
            img = comp(img, ell(tf, hx-0.035, hy-0.05, 0.015, 0.012), tan)
    else:
        raise ValueError(pose)
    return img

def finish(img, rng):
    im = img.reshape(64, SS, 64, SS, 3).mean((1, 3))
    im = im + rng.normal(scale=0.012, size=im.shape)
    im = np.clip(im, 0, 1)
    x = (im - 0.5)/0.25
    return x.transpose(2, 0, 1)

def render(spec, pose, bg, seed, s=1.0, ox=0.0, oy=0.0, flip=False, bg_seed=None, jitter=True, animal=True):
    rng_bg = np.random.default_rng(10000 + (bg_seed if bg_seed is not None else seed))
    rng_an = np.random.default_rng(20000 + seed)
    rng_tf = np.random.default_rng(30000 + seed)
    img = bg_make(bg, rng_bg)
    if jitter:
        s = s*rng_tf.uniform(0.9, 1.1); ox = ox + rng_tf.uniform(-0.05, 0.05); oy = oy + rng_tf.uniform(-0.04, 0.04)
        flip = bool(rng_tf.random() < 0.5)
    tf = Tf(s, ox, oy, flip)
    if animal:
        img = draw_animal(rng_an, img, spec, pose, tf)
    return finish(img, np.random.default_rng(40000+seed))

def ascii_img(x, step=2):
    im = np.clip(x.transpose(1, 2, 0)*0.25+0.5, 0, 1)
    lum = im.mean(2)
    ramp = " .:-=+*#%@"
    out = []
    for r in range(0, 64, step):
        out.append(''.join(ramp[min(9, int(lum[r, c]*9.999))] for c in range(64)))
    return '\n'.join(out)

BLACK = (38, 36, 38)
SPECS = {
 'abyssinian': dict(kind='cat', fur=(188, 118, 62), fur_amp=0.14, pattern='ticked', pat_col=(95, 55, 28), fluff=0.03, ears='erect', ear_size=1.3,
                    inner_ear=(215, 160, 130), eye_col=(170, 165, 60), tail='thin', body_thick=0.8, leg_len=0.22, leg_w=0.03, nose_col=(150, 80, 70)),
 'bengal': dict(kind='cat', fur=(208, 165, 105), fur_amp=0.12, pattern='spots', pat_col=(45, 30, 20), pat_f=13, pat_thr=0.6, white=['muzzle'], white_col=(235, 225, 205),
                fluff=0.03, ears='erect', ear_size=0.9, inner_ear=(215, 170, 150), eye_col=(150, 170, 70), tail='thin', body_thick=0.9, leg_len=0.2, leg_w=0.035, nose_col=(150, 80, 70)),
 'maine_coon': dict(kind='cat', fur=(112, 96, 80), fur_amp=0.2, pattern='tabby', pat_col=(35, 30, 26), pat_f=9, white=['chest', 'muzzle', 'paws'], fluff=0.13, streak=(40, 6),
                    ears='erect', ear_size=1.2, inner_ear=(200, 170, 160), eye_col=(170, 170, 70), ruff=True, tail='bushy', body_thick=1.15, body_len=1.1, leg_len=0.16, leg_w=0.05, nose_col=(150, 90, 80)),
 'great_pyrenees': dict(kind='dog', fur=(240, 237, 228), fur_amp=0.06, fluff=0.07, ears='floppy', ruff=True, tail='down', body_len=1.1, body_thick=1.2, leg_len=0.2, leg_w=0.06),
 'min_pin': dict(kind='dog', fur=BLACK, fur_amp=0.4, tan=['muzzle', 'chest', 'legs', 'brows'], fluff=0.01, ears='erect', ear_size=1.3, tail='up', body_len=0.9, body_thick=0.8, leg_len=0.26, leg_w=0.028, muzzle_size=0.85),
 'newfoundland': dict(kind='dog', fur=BLACK, fur_amp=0.45, fluff=0.09, ears='floppy', ruff=True, tail='down', body_len=1.15, body_thick=1.3, leg_len=0.18, leg_w=0.07, streak=(40, 8)),
 'pomeranian': dict(kind='dog', fur=(226, 152, 78), fur_amp=0.13, fluff=0.16, ears='erect', ear_size=0.6, ruff=True, tail='curl', body_len=0.75, body_thick=1.2, leg_len=0.1, leg_w=0.04, muzzle_size=0.75, streak=(40, 10)),
 'pug': dict(kind='dog', fur=(212, 182, 138), fur_amp=0.08, muzzle_col=(40, 34, 32), ear_col=(45, 38, 36), ears='fold', fluff=0.02, tail='curl', body_thick=1.1, leg_len=0.14, leg_w=0.05,
             head_rx=0.24, eye_r=0.032, muzzle_len=0.6, muzzle_size=1.1),
 'samoyed': dict(kind='dog', fur=(246, 246, 246), fur_amp=0.05, fluff=0.13, ears='erect', ear_size=0.8, ruff=True, smile=True, tail='curl', body_thick=1.15, leg_len=0.2, leg_w=0.055),
 'scottie': dict(kind='dog', fur=BLACK, fur_amp=0.45, fluff=0.06, ears='erect', ear_size=1.0, beard=True, tail='up', body_len=1.1, body_thick=1.0, leg_len=0.08, leg_w=0.05, streak=(40, 8)),
 'shiba': dict(kind='dog', fur=(212, 138, 72), fur_amp=0.10, white=['cheeks', 'chest', 'belly'], fluff=0.04, ears='erect', ear_size=0.9, tail='curl', leg_len=0.22, leg_w=0.045),
 'wheaten': dict(kind='dog', fur=(216, 188, 140), fur_amp=0.12, fluff=0.09, streak=(40, 6), ears='fold', beard=True, tail='up', leg_len=0.2, leg_w=0.06),
}
BREEDS = ['abyssinian', 'bengal', 'great_pyrenees', 'maine_coon', 'min_pin', 'newfoundland', 'pomeranian', 'pug', 'samoyed', 'scottie', 'shiba', 'wheaten']
'''
open('/work/render.py', 'w').write(code)
import sys
sys.path.insert(0, '/work')
import importlib, render
importlib.reload(render)
import numpy as np
for (b, pose, bg, seed) in [('samoyed', 'portrait', 'grass', 1), ('min_pin', 'side', 'indoor', 2), ('maine_coon', 'sit', 'indoor', 3), ('pug', 'lie', 'sofa', 4)]:
    x = render.render(render.SPECS[b], pose, bg, seed)
    im = x.transpose(1, 2, 0)*0.25+0.5
    print(b, pose, bg, 'shape', x.shape, 'mean rgb', (im.mean((0, 1))*255).round(), 'min/max', x.min().round(2), x.max().round(2))
    print(render.ascii_img(x))
