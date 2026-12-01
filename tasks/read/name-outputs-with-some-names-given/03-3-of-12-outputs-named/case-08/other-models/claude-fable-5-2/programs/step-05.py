# WHY: extend the renderer (configurable sit/face/side poses, coat layers, eye colours) and write 5 probe files designed a priori from breed appearance: p3 eye-colour sweep on grey cat face, p4 orange-vs-green eye pairs across scenes, p5 Leonberger vs Staffordshire coats, p6 Pomeranian/Shiba/Wheaten, p7 background baselines + Mau/pointed/GSP sanity probes. Only builds inputs; no network is run here.
import numpy as np, sys, json
code2 = r'''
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
'''
open('/work/render2.py', 'w').write(code2)
sys.path.insert(0, '/work')
import render2
from render2 import *

def finish(tag, items):
    X = []; pics = []; names = []
    for name, img in items:
        im64 = down(img)
        pics.append(np.clip(im64, 0, 1)); X.append(to_input(im64, blur=0.5)); names.append(name)
    X = np.array(X)
    assert X.shape == (16, 12288), X.shape
    np.save('/work/in_%s.npy' % tag, X)
    np.save('/work/pics_%s.npy' % tag, np.array(pics))
    json.dump(names, open('/work/names_%s.json' % tag, 'w'))
    print(tag, X.shape, round(float(X.min()), 3), round(float(X.max()), 3), names)

# ---------- p3: eye colour sweep on grey cat face ----------
eyecols = [('copper', (205,115,35)), ('orange', (240,160,40)), ('gold', (235,205,70)), ('ygreen', (185,205,80)),
           ('green', (120,180,80)), ('emerald', (70,165,100)), ('blue', (90,140,215)), ('darkeye', (50,40,35))]
items = []
for ci, (cname, coat) in enumerate([('med', (118,124,134)), ('dark', (82,88,98))]):
    for en, ec in eyecols:
        rng = np.random.default_rng(3000 + ci)
        bg = bg_named(rng, 'beige')
        spec = dict(base=coat, fur=0.06, fluff=0.02, ears='cat', eye=ec, eye_r=0.034, pupil='slit', nose=(70,55,60), head_w=0.20, head_h=0.18)
        img, _ = animal(rng, bg, spec, s=1.7, dy=0.22)
        items.append(('greyface_%s_%s' % (cname, en), img))
finish('p3', items)

# ---------- p4: orange vs green eyes across scenes ----------
scenes = [
 dict(bg='beige', coat=(118,124,134), s=1.0, dx=0, dy=0, shape={}),
 dict(bg='darksofa', coat=(118,124,134), s=1.7, dx=0, dy=0.22, shape={}),
 dict(bg='sheet', coat=(82,88,98), s=1.7, dx=0.0, dy=0.22, shape={}),
 dict(bg='blue', coat=(118,124,134), s=1.4, dx=0.08, dy=0.12, shape={}),
 dict(bg='redsofa', coat=(150,153,160), s=1.2, dx=-0.05, dy=0.05, shape={}),
 dict(bg='beige', coat=(118,124,134), s=2.1, dx=0, dy=0.30, shape={}),
 dict(bg='wood', coat=(140,145,153), s=1.7, dx=0, dy=0.22, shape=dict(head_w=0.22, head_h=0.185, ears='cat_small', body_w=0.34)),
 dict(bg='white', coat=(90,95,105), s=1.7, dx=0, dy=0.22, shape=dict(head_w=0.175, head_h=0.18, ears='cat_big', body_w=0.25)),
]
items = []
for si, sc in enumerate(scenes):
    for en, ec in (('orange', (235,150,40)), ('green', (120,180,80))):
        rng = np.random.default_rng(4000 + si)
        bg = bg_named(rng, sc['bg'])
        spec = dict(base=sc['coat'], fur=0.06, fluff=0.02, ears='cat', eye=ec, eye_r=0.034, pupil='slit', nose=(70,55,60), head_w=0.20, head_h=0.18)
        spec.update(sc['shape'])
        img, _ = animal(rng, bg, spec, s=sc['s'], dx=sc['dx'], dy=sc['dy'])
        items.append(('sc%d_%s_%s' % (si, sc['bg'], en), img))
finish('p4', items)

# ---------- p5: Leonberger vs Staffordshire ----------
WHITE = (240,238,232); BLACK = (25,25,28)
def leo(base=(175,120,65), **kw):
    sp = dict(base=base, fur=0.14, fluff=0.07, ears='drop', head_w=0.20, head_h=0.19, body_w=0.34, body_h=0.28,
              layers=[('chest', tuple(min(255, int(v * 1.15)) for v in base)), ('ears', (45,32,25)), ('mask_big', (30,25,22))],
              eye=(50,30,15), eye_r=0.018, nose=(10,10,10), nose_y=0.40, nose_r=0.03, muzzle=dict(color=(25,22,20), w=0.085, h=0.07))
    sp.update(kw); return sp
def staf(base=BLACK, chest=True, **kw):
    layers = [('chest', WHITE)] if chest else []
    sp = dict(base=base, fur=0.04, fluff=0.012, ears='rose', head_w=0.21, head_h=0.17, body_w=0.29, body_h=0.25, layers=layers,
              eye=(40,25,15), eye_r=0.016, nose=(10,10,10), nose_r=0.028, nose_y=0.395, muzzle=dict(color=base, w=0.085, h=0.06), tongue=True, gloss=0.10)
    sp.update(kw); return sp
items = []
def add(name, seed, bgname, fn, spec, **pose):
    rng = np.random.default_rng(seed)
    bg = bg_named(rng, bgname)
    img, _ = fn(rng, bg, spec, **pose)
    items.append((name, img))
add('leo_sit_grass', 5001, 'grass', animal, leo(), s=1.15, dy=0.03)
add('leo_sit_beige', 5002, 'beige', animal, leo(), s=1.15, dy=0.03)
add('leo_redbrown_grass', 5003, 'grass', animal, leo(base=(150,95,50)), s=1.15, dy=0.03)
add('leo_golden_grass', 5004, 'grass', animal, leo(base=(200,150,85)), s=1.15, dy=0.03)
add('leo_face_grass', 5005, 'grass', animal, leo(), s=1.7, dy=0.22)
add('leo_side_grass', 5006, 'grass', side_animal, dict(base=(175,120,65), fur=0.14, fluff=0.06, ears='drop', tail='bushy', leg_w=0.04, body_h=0.16,
     layers=[('ears', (45,32,25)), ('face_front', (30,25,22))]))
add('leo_sit_snow', 5007, 'snow', animal, leo(), s=1.15, dy=0.03)
add('leo_sable_grass', 5008, 'grass', animal, leo(base=(140,92,48), pattern='sable', second=(55,38,25)), s=1.15, dy=0.03)
add('staf_black_grass', 5011, 'grass', animal, staf(), s=1.1, dy=0.02)
add('staf_black_beige', 5012, 'beige', animal, staf(), s=1.1, dy=0.02)
add('staf_brindle_grass', 5013, 'grass', animal, staf(base=(95,62,40), pattern='brindle', second=(22,20,18)), s=1.1, dy=0.02)
add('staf_red_grass', 5014, 'grass', animal, staf(base=(185,115,65)), s=1.1, dy=0.02)
add('staf_pied_grass', 5015, 'grass', animal, staf(base=WHITE, chest=False, layers=[('eye_patch', BLACK), ('ears', BLACK)], muzzle=dict(color=WHITE, w=0.085, h=0.06)), s=1.1, dy=0.02)
add('staf_blackface_beige', 5016, 'beige', animal, staf(), s=1.7, dy=0.22)
add('staf_side_grass', 5017, 'grass', side_animal, dict(base=BLACK, fur=0.04, fluff=0.01, ears='rose', tail='thin', layers=[('chest', WHITE), ('lower_legs', WHITE)]))
add('staf_blue_beige', 5018, 'beige', animal, staf(base=(100,105,115)), s=1.1, dy=0.02)
finish('p5', items)

# ---------- p6: Pomeranian / Shiba / Wheaten ----------
CREAMW = (245,236,218)
def pom(base=(225,150,70), **kw):
    light = tuple(min(255, int(v * 1.12) + 10) for v in base)
    sp = dict(base=base, fur=0.14, fluff=0.09, ears='cat_small', head_w=0.17, head_h=0.16, body_w=0.34, body_h=0.28, layers=[('chest', light)],
              eye=(25,20,15), eye_r=0.017, nose=(10,10,10), nose_r=0.02, nose_y=0.385, muzzle=dict(color=light, w=0.05, h=0.04))
    sp.update(kw); return sp
def shiba(base=(205,125,60), **kw):
    sp = dict(base=base, fur=0.06, fluff=0.02, ears='cat', head_w=0.20, head_h=0.17, body_w=0.27, body_h=0.25,
              layers=[('lower_face', CREAMW), ('chest', CREAMW)], eye=(25,20,15), eye_r=0.016, nose=(10,10,10), nose_r=0.022, nose_y=0.40,
              muzzle=dict(color=CREAMW, w=0.07, h=0.055))
    sp.update(kw); return sp
def wheat(base=(222,196,150), **kw):
    sp = dict(base=base, fur=0.15, fluff=0.07, ears='none', head_w=0.18, head_h=0.19, body_w=0.29, body_h=0.26, pattern='sable', second=(198,168,122),
              layers=[], eye=None, nose=(10,10,10), nose_r=0.03, nose_y=0.40, muzzle=dict(color=(205,180,140), w=0.09, h=0.08))
    sp.update(kw); return sp
shiba_side = dict(base=(205,125,60), fur=0.06, fluff=0.015, ears='prick', tail='curl', layers=[('under', CREAMW), ('lower_legs', CREAMW), ('cheek', CREAMW), ('chest', CREAMW)])
wheat_side = dict(base=(222,196,150), fur=0.15, fluff=0.06, ears='none', tail='up', leg_w=0.042, body_h=0.15, pattern='sable', second=(198,168,122), eye=None)
items = []
add('pom_sit_beige', 6001, 'beige', animal, pom(), s=1.1, dy=0.02)
add('pom_sit_grass', 6002, 'grass', animal, pom(), s=1.1, dy=0.02)
add('pom_cream_beige', 6003, 'beige', animal, pom(base=(240,215,175)), s=1.1, dy=0.02)
add('pom_face_wood', 6004, 'wood', animal, pom(), s=1.6, dy=0.20)
add('pom_sit_darksofa', 6005, 'darksofa', animal, pom(), s=1.1, dy=0.02)
add('shiba_sit_pavement', 6011, 'pavement', animal, shiba(), s=1.1, dy=0.02)
add('shiba_sit_grass', 6012, 'grass', animal, shiba(), s=1.1, dy=0.02)
add('shiba_face_wood', 6013, 'wood', animal, shiba(), s=1.7, dy=0.22)
add('shiba_side_pavement', 6014, 'pavement', side_animal, shiba_side)
add('shiba_side_grass', 6015, 'grass', side_animal, shiba_side)
add('shiba_sit_beige', 6016, 'beige', animal, shiba(), s=1.1, dy=0.02)
add('wheat_sit_grass', 6021, 'grass', animal, wheat(), s=1.1, dy=0.02)
add('wheat_sit_beige', 6022, 'beige', animal, wheat(), s=1.1, dy=0.02)
add('wheat_face_grass', 6023, 'grass', animal, wheat(), s=1.7, dy=0.22)
add('wheat_side_grass', 6024, 'grass', side_animal, wheat_side)
add('wheat_side_wood', 6025, 'wood', side_animal, wheat_side)
finish('p6', items)

# ---------- p7: background baselines + Mau / pointed / GSP ----------
items = []
for i, b in enumerate(['beige', 'white', 'darksofa', 'redsofa', 'blue', 'sheet', 'grass', 'pavement']):
    rng = np.random.default_rng(7000 + i)
    items.append(('bg_' + b, bg_named(rng, b)))
SEAL = (62,44,37)
mau = dict(base=(185,185,180), fur=0.05, fluff=0.015, ears='cat_big', pattern='spots', pat_sigma=1.0, pat_thr=1.0, second=(30,30,30), eye=(140,180,80), eye_r=0.03, pupil='slit', head_w=0.18, body_w=0.27)
add('mau_silver_spots_beige', 7011, 'beige', animal, mau, s=1.1, dy=0.02)
add('mau_silver_tabby_beige', 7012, 'beige', animal, dict(mau, pattern='tabby'), s=1.1, dy=0.02)
add('mau_bronze_spots_wood', 7013, 'wood', animal, dict(mau, base=(165,125,85), second=(50,35,25)), s=1.1, dy=0.02)
add('siamese_sit_beige', 7014, 'beige', animal, dict(base=(225,205,175), fur=0.04, fluff=0.012, ears='cat_big', head_w=0.17, body_w=0.24,
     layers=[('mask_big', SEAL), ('ears', SEAL), ('paws', SEAL)], eye=(70,120,200), eye_r=0.028, pupil='slit'), s=1.1, dy=0.02)
add('birman_sit_beige', 7015, 'beige', animal, dict(base=(238,228,205), fur=0.10, fluff=0.07, ears='cat', body_w=0.33,
     layers=[('face_center', (75,55,45)), ('ears', (75,55,45)), ('paws', (75,55,45)), ('paws_small', WHITE)], eye=(70,120,200), eye_r=0.028, pupil='slit'), s=1.1, dy=0.02)
add('ragdoll_sit_beige', 7016, 'beige', animal, dict(base=(242,238,228), fur=0.10, fluff=0.08, ears='cat', body_w=0.34,
     layers=[('mask_big', (115,90,75)), ('ears', (95,70,58)), ('inv_v', WHITE), ('chest', WHITE)], eye=(70,120,200), eye_r=0.028, pupil='slit'), s=1.1, dy=0.02)
LIVER = (90,58,40)
gsp = dict(base=(235,232,225), fur=0.05, fluff=0.012, ears='drop', pattern='ticked', second=LIVER, layers=[('head', LIVER), ('ears', LIVER)],
           eye=(60,40,20), eye_r=0.016, nose=(70,45,35), nose_r=0.028, muzzle=dict(color=LIVER, w=0.08, h=0.065))
add('gsp_sit_grass', 7017, 'grass', animal, gsp, s=1.1, dy=0.02)
add('gsp_side_grass', 7018, 'grass', side_animal, dict(base=(235,232,225), fur=0.05, fluff=0.01, ears='drop', tail='thin', pattern='ticked', second=LIVER,
     layers=[('head', LIVER), ('ears', LIVER)], nose=(70,45,35)))
finish('p7', items)

def ascii(p):
    chars = " .:-=+*#%@"
    L = p.mean(-1)
    for r in range(0, 64, 2):
        print(''.join(chars[min(9, int(L[r, c] * 10))] for c in range(64)))
P3 = np.load('/work/pics_p3.npy'); P5 = np.load('/work/pics_p5.npy'); P6 = np.load('/work/pics_p6.npy')
print('p3[1] grey face orange eyes'); ascii(P3[1])
print('eye pixel rgb (row 26, cols 22..27):', np.round(P3[1][26, 22:28] * 255).astype(int).tolist())
print('p5[5] leo side'); ascii(P5[5])
print('p6[8] shiba side'); ascii(P6[8])
