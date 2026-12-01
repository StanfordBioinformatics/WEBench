# WHY: write two a-priori probe files for the Pom/Shiba/Wheaten units: p24 white-marked coats over a base-colour sweep (cream..brown) on grass and pavement; p25 pale 'sunlit wheat' variants (solid, light-gradient, cream+tan mottled coarse/fine, cream+orange mottled, eyeless/earless versions, solid tan) on grass and pavement. Only builds inputs; no network is run here.
import numpy as np, sys, json
sys.path.insert(0, '/work')
from render2 import *
from render2 import _tools, _pattern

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

NEARWHITE = (250,246,238)
# ---------- p24: white-marked coat, base colour sweep ----------
bases = [('cream', (240,222,190)), ('wheat', (222,196,150)), ('tan', (195,155,105)), ('gold', (215,170,105)),
         ('lightorange', (235,180,110)), ('orange', (225,150,70)), ('red', (200,115,50)), ('brown', (130,85,50))]
items = []
for bi, bgname in enumerate(['grass', 'pavement']):
    for cn, base in bases:
        rng = np.random.default_rng(24000 + bi)
        bg = bg_named(rng, bgname)
        sp = dict(base=base, fur=0.10, fluff=0.05, ears='cat_small', head_w=0.19, head_h=0.17, body_w=0.30, body_h=0.26,
                  layers=[('lower_face', NEARWHITE), ('chest', NEARWHITE)], muzzle=dict(color=NEARWHITE, w=0.07, h=0.055),
                  eye=(25,20,15), eye_r=0.017, nose=(10,10,10), nose_r=0.022, nose_y=0.40)
        img, _ = animal(rng, bg, sp, s=1.1, dy=0.02)
        items.append(('whitemarked_%s_%s' % (cn, bgname), img))
finish('p24', items)

# ---------- p25: sunlit / mottled pale variants ----------
def animal_lit(rng, bg, spec, s=1.1, dy=0.02):
    """like render2.animal but with an optional smooth light gradient between two colours (spec['lit']=(light, dark))."""
    X, Y, E, T, R = _tools(s, 0.0, dy)
    hw = spec.get('head_w', 0.19); hh = spec.get('head_h', 0.18)
    bw = spec.get('body_w', 0.30); bh = spec.get('body_h', 0.26)
    fluff = spec.get('fluff', 0.06); fur = spec.get('fur', 0.12)
    body = E(0.5, 0.66, bw, bh); head = E(0.5, 0.34, hw, hh)
    m = (np.maximum(body, head) + fluff * sm_noise(rng, 0.8 * s)) > 0
    ek = spec.get('ears', 'cat_small')
    if ek == 'cat_small':
        ears = T((0.33, 0.26), (0.35, 0.13), (0.44, 0.19)) | T((0.67, 0.26), (0.65, 0.13), (0.56, 0.19))
    else:
        ears = np.zeros(m.shape, dtype=bool)
    m = m | ears
    def col(c):
        return tex_color(rng, c, fur, fur * 0.8, 0.04, s_fine=0.6 * s, s_mid=2.0 * s)
    c = col(spec['base'])
    sp = _pattern(rng, spec, X, Y, s)
    if sp is not None:
        c2 = col(spec.get('second', (0, 0, 0)))
        c[sp] = c2[sp]
    if spec.get('lit') is not None:
        light, dark = spec['lit']
        t = np.clip(0.5 + 1.6 * ((X - 0.5) * 0.6 + (Y - 0.5) * 0.8), 0, 1)   # 0 = top-left lit, 1 = bottom-right shadow
        cl = col(light); cd = col(dark)
        c = cl * (1 - t[..., None]) + cd * t[..., None]
    shade = 1.0 - 0.2 * np.clip(Y - 0.3, 0, 1)
    c = c * shade[..., None]
    img = bg.copy(); img[m] = c[m]
    mz = spec.get('muzzle')
    if mz is not None:
        mm = (E(0.5, 0.415, mz.get('w', 0.08), mz.get('h', 0.07)) > 0)
        cm = col(mz['color']) * shade[..., None]
        img[mm] = cm[mm]
    eye = spec.get('eye', (25, 20, 15))
    if eye is not None:
        er = 0.017
        e = (E(0.43, 0.32, er, er * 0.8) > 0) | (E(0.57, 0.32, er, er * 0.8) > 0)
        img[e] = rgb(eye)
    nr = spec.get('nose_r', 0.026)
    img[E(0.5, 0.40, nr, nr * 0.75) > 0] = rgb((10, 10, 10))
    return img
WHEAT = (222,196,150); CREAMHI = (245,238,220); TAN = (195,155,105); ORANGE = (225,150,70)
variants = [
 ('solidwheat', dict(base=WHEAT)),
 ('litgradient', dict(base=WHEAT, lit=((250,245,232), (185,145,95)))),
 ('mottle_creamtan_coarse', dict(base=CREAMHI, pattern='sable', second=TAN)),
 ('mottle_creamtan_fine', dict(base=CREAMHI, pattern='spots', pat_sigma=1.2, pat_thr=0.2, second=TAN)),
 ('mottle_creamorange', dict(base=CREAMHI, pattern='sable', second=ORANGE)),
 ('mottle_creamtan_noeyes_noears', dict(base=CREAMHI, pattern='sable', second=TAN, eye=None, ears='none')),
 ('litgradient_noeyes_noears', dict(base=WHEAT, lit=((250,245,232), (185,145,95)), eye=None, ears='none')),
 ('solidtan', dict(base=TAN)),
]
items = []
for bi, bgname in enumerate(['grass', 'pavement']):
    for vn, sp in variants:
        rng = np.random.default_rng(25000 + bi)
        bg = bg_named(rng, bgname)
        items.append(('%s_%s' % (vn, bgname), animal_lit(rng, bg, sp)))
finish('p25', items)
P = np.load('/work/pics_p25.npy')
for i in (1, 2):
    print(json.load(open('/work/names_p25.json'))[i], 'mean rgb of centre patch:', np.round(P[i][36:48, 26:38].mean((0, 1)) * 255).astype(int),
          ' top-left of animal:', np.round(P[i][18:24, 22:28].mean((0, 1)) * 255).astype(int), ' bottom-right:', np.round(P[i][48:54, 38:44].mean((0, 1)) * 255).astype(int))
