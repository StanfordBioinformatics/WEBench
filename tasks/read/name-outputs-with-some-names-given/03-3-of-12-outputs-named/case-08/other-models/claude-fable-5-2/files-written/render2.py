
import numpy as np
from render import *

BGS = {
 'beige':   ('indoor', (190,180,165), (140,115,90)),
 'white':   ('indoor', (225,222,215), (150,148,145)),
 'darksofa':('indoor', (60,50,45), (95,70,55)),
 'redsofa': ('indoor', (150,60,50), (120,45,40)),
 'blue':    ('indoor', (80,100,150), (70,85,130)),
 'sheet':   ('indoor', (235,235,235), (215,215,220)),
 'wood':    ('indoor', (170,150,125), (150,105,65)),
 'grass':   ('grass',),
 'pavement':('indoor', (125,125,128), (155,153,148)),
 'snow':    ('indoor', (215,222,235), (238,240,246)),
}
def bg_named(rng, name, split=0.55):
    b = BGS[name]
    if b[0] == 'grass':
        return bg_grass(rng)
    return bg_indoor(rng, b[1], b[2], split=split)

def _tools(s, dx, dy):
    X = (xx - 0.5 - dx) / s + 0.5
    Y = (yy - 0.5 - dy) / s + 0.5
    def E(cx, cy, rx, ry, ang=0.0):
        c, sn = np.cos(ang), np.sin(ang)
        x = X - cx; y = Y - cy
        xr = c * x + sn * y; yr = -sn * x + c * y
        return 1.0 - np.sqrt((xr / rx) ** 2 + (yr / ry) ** 2)
    def T(p0, p1, p2):
        def side(a, b):
            return (X - a[0]) * (b[1] - a[1]) - (Y - a[1]) * (b[0] - a[0])
        d0 = side(p0, p1); d1 = side(p1, p2); d2 = side(p2, p0)
        neg = (d0 < 0) | (d1 < 0) | (d2 < 0)
        pos = (d0 > 0) | (d1 > 0) | (d2 > 0)
        return ~(neg & pos)
    def R(x0, x1, y0, y1):
        return (X >= x0) & (X <= x1) & (Y >= y0) & (Y <= y1)
    return X, Y, E, T, R

def _pattern(rng, spec, X, Y, s):
    pat = spec.get('pattern')
    if pat == 'spots':
        return sm_noise(rng, spec.get('pat_sigma', 1.3) * s) > spec.get('pat_thr', 0.9)
    if pat == 'ticked':
        return (sm_noise(rng, 0.45 * s) > 0.5) | (sm_noise(rng, 5.0 * s) > 0.7)
    if pat == 'brindle':
        return sm_noise(rng, 0, aniso=(3.0 * s, 0.5 * s)) > 0.2
    if pat == 'tabby':
        ph = 80.0 * (X + 0.2 * np.sin(7.0 * Y)) + 1.2 * sm_noise(rng, 3.0 * s)
        return np.sin(ph) > 0.35
    if pat == 'sable':
        return sm_noise(rng, 2.5 * s) > 0.3
    return None

def animal(rng, bg, spec, s=1.0, dx=0.0, dy=0.0):
    X, Y, E, T, R = _tools(s, dx, dy)
    hw = spec.get('head_w', 0.19); hh = spec.get('head_h', 0.18)
    bw = spec.get('body_w', 0.30); bh = spec.get('body_h', 0.26)
    fluff = spec.get('fluff', 0.025)
    fur = spec.get('fur', 0.08)
    body = E(0.5, 0.66, bw, bh)
    head = E(0.5, 0.34, hw, hh)
    m = (np.maximum(body, head) + fluff * sm_noise(rng, 0.8 * s)) > 0
    ek = spec.get('ears', 'cat')
    if ek == 'cat':
        ears = T((0.34, 0.27), (0.38, 0.09), (0.48, 0.20)) | T((0.66, 0.27), (0.62, 0.09), (0.52, 0.20))
    elif ek == 'cat_big':
        ears = T((0.31, 0.30), (0.35, 0.03), (0.49, 0.19)) | T((0.69, 0.30), (0.65, 0.03), (0.51, 0.19))
    elif ek == 'cat_small':
        ears = T((0.33, 0.26), (0.35, 0.13), (0.44, 0.19)) | T((0.67, 0.26), (0.65, 0.13), (0.56, 0.19))
    elif ek == 'drop':
        ears = (E(0.30, 0.37, 0.055, 0.13, 0.25) > 0) | (E(0.70, 0.37, 0.055, 0.13, -0.25) > 0)
    elif ek == 'rose':
        ears = T((0.33, 0.24), (0.27, 0.17), (0.42, 0.18)) | T((0.67, 0.24), (0.73, 0.17), (0.58, 0.18))
    else:
        ears = np.zeros(m.shape, dtype=bool)
    m = m | ears
    def col(c, f=None):
        f = fur if f is None else f
        return tex_color(rng, c, f, f * 0.8, 0.04, s_fine=0.6 * s, s_mid=2.0 * s)
    c = col(spec['base'])
    sp = _pattern(rng, spec, X, Y, s)
    if sp is not None:
        c2 = col(spec.get('second', (0, 0, 0)))
        c[sp] = c2[sp]
    regions = {
        'head': head > 0, 'body': body > 0, 'ears': ears,
        'face_center': E(0.5, 0.37, 0.10, 0.10) > 0,
        'mask_big': E(0.5, 0.36, 0.14, 0.13) > 0,
        'muzzle_area': E(0.5, 0.42, 0.08, 0.065) > 0,
        'lower_face': E(0.5, 0.45, 0.16, 0.10) > 0,
        'chest': E(0.5, 0.66, 0.10, 0.17) > 0,
        'chest_small': E(0.5, 0.60, 0.06, 0.09) > 0,
        'belly': E(0.5, 0.74, 0.17, 0.18) > 0,
        'paws': E(0.5, 0.92, 0.25, 0.05) > 0,
        'paws_small': (E(0.40, 0.915, 0.06, 0.035) > 0) | (E(0.60, 0.915, 0.06, 0.035) > 0),
        'legs': (E(0.38, 0.84, 0.05, 0.12) > 0) | (E(0.62, 0.84, 0.05, 0.12) > 0),
        'back': (body > 0) & ~(E(0.5, 0.70, 0.21, 0.24) > 0),
        'eye_patch': E(0.42, 0.31, 0.075, 0.075) > 0,
        'blaze': E(0.5, 0.31, 0.025, 0.12) > 0,
        'inv_v': T((0.5, 0.27), (0.39, 0.47), (0.61, 0.47)),
        'top_head': (head > 0) & (Y < 0.30),
    }
    for reg, color in spec.get('layers', []):
        msk = regions[reg]
        c2 = col(color)
        c[msk] = c2[msk]
    shade = 1.0 - 0.25 * np.clip(Y - 0.3, 0, 1)
    c = c * shade[..., None]
    if spec.get('gloss', 0) > 0:
        g = spec['gloss'] * np.exp(-((Y - 0.56 - 0.25 * (X - 0.5)) / 0.035) ** 2) * (body > 0)
        c = c + g[..., None]
    img = bg.copy()
    img[m] = c[m]
    mz = spec.get('muzzle')
    if mz is not None:
        mm = (E(0.5, 0.415, mz.get('w', 0.075), mz.get('h', 0.06)) > 0)
        cm = col(mz['color']) * shade[..., None]
        img[mm] = cm[mm]
    eye = spec.get('eye', (30, 25, 20))
    er = spec.get('eye_r', 0.028); ey = spec.get('eye_y', 0.32); ex = spec.get('eye_dx', 0.07)
    if eye is not None:
        e = (E(0.5 - ex, ey, er, er * 0.8) > 0) | (E(0.5 + ex, ey, er, er * 0.8) > 0)
        img[e] = rgb(eye)
        if spec.get('pupil', 'round') == 'slit':
            p = (E(0.5 - ex, ey, er * 0.3, er * 0.75) > 0) | (E(0.5 + ex, ey, er * 0.3, er * 0.75) > 0)
        else:
            p = (E(0.5 - ex, ey, er * 0.45, er * 0.45) > 0) | (E(0.5 + ex, ey, er * 0.45, er * 0.45) > 0)
        img[p] = rgb((8, 8, 8))
    nose = spec.get('nose', (40, 25, 25))
    if nose is not None:
        nr = spec.get('nose_r', 0.022)
        n = E(0.5, spec.get('nose_y', 0.40), nr, nr * 0.75) > 0
        img[n] = rgb(nose)
    if spec.get('tongue'):
        t = E(0.5, 0.475, 0.03, 0.04) > 0
        img[t] = rgb((225, 120, 130))
    return img, m

def side_animal(rng, bg, spec, s=1.0, dx=0.0, dy=0.0):
    X, Y, E, T, R = _tools(s, dx, dy)
    fluff = spec.get('fluff', 0.02); fur = spec.get('fur', 0.08)
    torso = E(0.53, 0.50, 0.27, spec.get('body_h', 0.13))
    neck = E(0.31, 0.42, 0.10, 0.13, -0.6)
    head = E(0.23, 0.31, 0.105, 0.095)
    muz = E(0.135, 0.345, 0.07, 0.045)
    f = np.maximum.reduce([torso, neck, head, muz]) + fluff * sm_noise(rng, 0.8 * s)
    m = f > 0
    lw = spec.get('leg_w', 0.03)
    legs = R(0.31 - lw, 0.31 + lw, 0.5, 0.83) | R(0.40 - lw, 0.40 + lw, 0.5, 0.80) | R(0.68 - lw, 0.68 + lw, 0.5, 0.80) | R(0.76 - lw, 0.76 + lw, 0.5, 0.83)
    tk = spec.get('tail', 'thin')
    if tk == 'curl':
        tail = (E(0.80, 0.36, 0.085, 0.085) > 0) & (E(0.80, 0.36, 0.04, 0.04) <= 0)
    elif tk == 'up':
        tail = R(0.775, 0.815, 0.25, 0.45)
    elif tk == 'bushy':
        tail = E(0.84, 0.60, 0.06, 0.17, 0.3) > 0
    else:
        tail = E(0.86, 0.47, 0.09, 0.018, -0.3) > 0
    ek = spec.get('ears', 'prick')
    if ek == 'prick':
        ears = T((0.22, 0.24), (0.25, 0.13), (0.31, 0.25))
    elif ek == 'drop':
        ears = E(0.27, 0.34, 0.045, 0.09, 0.2) > 0
    elif ek == 'rose':
        ears = T((0.24, 0.23), (0.30, 0.19), (0.31, 0.27))
    else:
        ears = np.zeros(m.shape, dtype=bool)
    m = m | legs | tail | ears
    def col(c, f=None):
        f = fur if f is None else f
        return tex_color(rng, c, f, f * 0.8, 0.04, s_fine=0.6 * s, s_mid=2.0 * s)
    c = col(spec['base'])
    sp = _pattern(rng, spec, X, Y, s)
    if sp is not None:
        c2 = col(spec.get('second', (0, 0, 0)))
        c[sp] = c2[sp]
    regions = {
        'head': (head > 0) | (muz > 0), 'ears': ears, 'muzzle': muz > 0,
        'face_front': E(0.15, 0.34, 0.09, 0.07) > 0,
        'under': (torso > 0) & (E(0.53, 0.44, 0.30, 0.12) <= 0),
        'legs': legs, 'lower_legs': legs & (Y > 0.68),
        'chest': E(0.32, 0.52, 0.07, 0.10) > 0,
        'cheek': E(0.21, 0.36, 0.07, 0.05) > 0,
        'tail': tail, 'back': (torso > 0) & (Y < 0.47), 'torso': torso > 0,
    }
    for reg, color in spec.get('layers', []):
        msk = regions[reg]
        c2 = col(color)
        c[msk] = c2[msk]
    shade = 1.0 - 0.3 * np.clip(Y - 0.3, 0, 1)
    c = c * shade[..., None]
    img = bg.copy()
    img[m] = c[m]
    eye = spec.get('eye', (25, 20, 15))
    if eye is not None:
        img[E(0.20, 0.29, 0.014, 0.014) > 0] = rgb(eye)
    nose = spec.get('nose', (10, 10, 10))
    if nose is not None:
        img[E(0.072, 0.335, 0.018, 0.016) > 0] = rgb(nose)
    return img, m
