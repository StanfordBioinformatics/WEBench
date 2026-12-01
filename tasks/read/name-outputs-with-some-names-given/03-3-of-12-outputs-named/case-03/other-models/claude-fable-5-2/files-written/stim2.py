
import numpy as np, sys
sys.path.insert(0, '/work')
import stim
from scipy import ndimage as ndi
R = stim.R
def aniso(rng, sy, sx):
    n = ndi.gaussian_filter(rng.standard_normal((R, R)), (sy, sx), mode='reflect')
    return n / n.std()
def bg2(name, rng):
    if name == 'grassT':
        b = stim.make_bg('grass', rng)
        return b * (1 + 0.16 * stim.nz(rng, 2.5))[..., None]
    if name == 'indoorT':
        b = stim.make_bg('indoor', rng)
        return b * (1 + 0.10 * stim.nz(rng, 2.5))[..., None]
    return stim.make_bg(name, rng)
def render(P, bg, seed, blur=2.0):
    rng = np.random.default_rng(seed)
    b = bg2(bg, rng)
    A, al = stim.animal(P, rng)
    if P.get('strand', 0):
        A = np.clip(A * (1 + P['strand'] * aniso(rng, 9, 1.8))[..., None], 0, 255)
    return stim.compose(b, [(A, al)], rng, blur=blur)
def render_bg(bg, seed):
    rng = np.random.default_rng(seed)
    return stim.compose(bg2(bg, rng), [], rng)
def blob2(col, bg, seed, shaggy=False, cx=0.5, cy=0.56, rx=0.3, ry=0.27):
    rng = np.random.default_rng(seed)
    b = bg2(bg, rng)
    if shaggy:
        Nf = stim.nz(rng, 5.0); m = stim.ell_mask(cx, cy, rx, ry, 0.0, 0.006, 0.3, Nf)
        t = 1 + 0.16 * stim.nz(rng, 3.5) + 0.14 * aniso(rng, 9, 1.8) + 0.08 * stim.nz(rng, 18)
    else:
        m = stim.ell_mask(cx, cy, rx, ry, 0.0, 0.006, 0.0, None)
        t = 1 + 0.025 * stim.nz(rng, 1.5) + 0.08 * stim.nz(rng, 18)
    A = np.empty((R, R, 3)); A[:] = np.asarray(col, float)
    A = np.clip(A * t[..., None], 0, 255)
    return stim.compose(b, [(A, m)], rng)
SHAGGY = dict(fluff=0.3, fluff_sigma=5.0, tex=0.16, tex_sigma=3.5, strand=0.14)
def dogG1(pattern, coat):
    W = stim.WHITE; K = (30, 28, 28); BR = (150, 100, 60); CR = (235, 215, 180); OR = (200, 120, 50)
    if coat == 'smooth':
        P = dict(hw=1.2, hh=0.98, bw=1.45, ears='rose', fluff=0.0, tex=0.03, nose=stim.BLACK, nose_w=0.2, eye=(40, 30, 25))
    else:
        P = dict(hw=1.05, hh=1.0, bw=1.3, ears='drop', ear_l=0.9, nose=stim.BLACK, eye=(30, 25, 22)); P.update(SHAGGY)
    if pattern == 'white':
        P.update(body=W, ear=(228, 200, 190) if coat == 'smooth' else (225, 215, 200))
    elif pattern == 'white_blackpatch':
        P.update(body=W, ear=K, patches=[(0.5, -0.15, 0.5, 0.55, K, 'head'), (-0.55, 2.3, 0.7, 0.8, K, 'body')])
    elif pattern == 'white_brownpatch':
        P.update(body=W, ear=BR, patches=[(0.5, -0.15, 0.5, 0.55, BR, 'head'), (-0.55, 2.3, 0.7, 0.8, BR, 'body')])
    elif pattern == 'black':
        P.update(body=K, ear=K, nose=(10, 10, 10), eye=(70, 50, 35))
    elif pattern == 'black_white':
        P.update(body=K, ear=K, chest=W, chest_w=0.6, blaze=W, blaze_w=0.25, muzzle=W, leg=W)
    elif pattern == 'cream':
        P.update(body=CR, ear=(205, 180, 140))
    elif pattern == 'white_blackspeck':
        P.update(body=W, ear=K, speck=(K, 0.2, 2.5))
    elif pattern == 'white_orangespeck':
        P.update(body=W, ear=OR, speck=(OR, 0.2, 2.5))
    else:
        raise ValueError(pattern)
    return P
PATTERNS = ['white', 'white_blackpatch', 'white_brownpatch', 'black', 'black_white', 'cream', 'white_blackspeck', 'white_orangespeck']
def cat(coat, mask, body, extra=None):
    bodies = {'white': (243, 238, 228), 'cream': (232, 215, 185), 'tan': (195, 172, 140), 'dtan': (160, 135, 110)}
    masks = {'dark': (55, 38, 30), 'mid': (125, 105, 95), 'none': None}
    bc = bodies[body]; mc = masks[mask]
    P = dict(body=bc, head=bc, ears='point', eye=stim.BLUE, pupil='slit')
    if coat == 'sleek':
        P.update(fluff=0.0, tex=0.03, hw=1.0, bw=1.1, ear_h=1.15)
    else:
        P.update(fluff=0.28, fluff_sigma=5.0, tex=0.15, tex_sigma=3.5, strand=0.10, hw=1.12, bw=1.45, ear_h=0.75,
                 ruff=tuple(min(255, c + 8) for c in bc), ruff_v=0.7, ruff_w=1.3, ruff_h=1.05)
    if mc is not None:
        P.update(mask=mc, mask_w=0.72, mask_h=0.66, ear=mc, nose=tuple(int(c * 0.7) for c in mc), leg=mc, tail=mc)
    else:
        P.update(ear=tuple(int(c * 0.92) for c in bc), nose=stim.PINK)
    if extra:
        P.update(extra)
    return P
V = {'sit': dict(cx=0.5, cy=0.28, s=0.15), 'face': dict(cx=0.5, cy=0.47, s=0.3), 'half': dict(cx=0.5, cy=0.36, s=0.2)}
