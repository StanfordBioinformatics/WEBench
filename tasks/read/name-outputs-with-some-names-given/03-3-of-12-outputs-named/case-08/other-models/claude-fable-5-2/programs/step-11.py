# WHY: write 4 more a-priori designed probe files: p8 factorial (texture x white markings x colour x background) for the Pom/Shiba/Wheaten units, p9 coat-colour sweep of a fluffy dog on two backgrounds, p10 British-Shorthair-vs-Russian-Blue shape x eye x pose x background factorial, p11 feature dissection of the Staffordshire/Leonberger drawings. Only builds inputs; no network is run here.
import numpy as np, sys, json
sys.path.insert(0, '/work')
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

CREAMW = (245,236,218); WHITE = (240,238,232); BLACK = (25,25,28)

# ---------- p8: factorial for group C ----------
def cdog(base, fluffy, white):
    sp = dict(base=base, ears='cat', head_w=0.19, head_h=0.17, body_w=0.30, body_h=0.26,
              eye=(25,20,15), eye_r=0.016, nose=(10,10,10), nose_r=0.022, nose_y=0.40)
    if fluffy: sp.update(fur=0.15, fluff=0.09)
    else: sp.update(fur=0.05, fluff=0.015)
    if white: sp.update(layers=[('lower_face', CREAMW), ('chest', CREAMW)], muzzle=dict(color=CREAMW, w=0.07, h=0.055))
    else: sp.update(layers=[], muzzle=dict(color=base, w=0.07, h=0.055))
    return sp
items = []
for bi, bgname in enumerate(['wood', 'grass']):
    for cname, base in (('red', (205,125,60)), ('wheat', (222,196,150))):
        for fl in (0, 1):
            for wh in (0, 1):
                rng = np.random.default_rng(8000 + bi)
                bg = bg_named(rng, bgname)
                img, _ = animal(rng, bg, cdog(base, fl, wh), s=1.1, dy=0.02)
                items.append(('%s_%s_%s_%s' % (bgname, cname, 'fluffy' if fl else 'sleek', 'white' if wh else 'solid'), img))
finish('p8', items)

# ---------- p9: colour sweep, fluffy dog ----------
sweep = [('white', (245,243,238)), ('cream', (240,222,190)), ('wheat', (222,196,150)), ('gold', (215,170,105)),
         ('orange', (225,150,70)), ('red', (200,115,50)), ('brown', (130,85,50)), ('black', (28,27,28))]
items = []
for bi, bgname in enumerate(['grass', 'pavement']):
    for cname, base in sweep:
        rng = np.random.default_rng(9000 + bi)
        bg = bg_named(rng, bgname)
        sp = dict(base=base, fur=0.14, fluff=0.08, ears='cat_small', head_w=0.18, head_h=0.17, body_w=0.32, body_h=0.27,
                  eye=(25,20,15), eye_r=0.017, nose=(10,10,10), nose_r=0.022, nose_y=0.39)
        img, _ = animal(rng, bg, sp, s=1.1, dy=0.02)
        items.append(('fluffy_%s_%s' % (cname, bgname), img))
finish('p9', items)

# ---------- p10: BSH vs RB shape x eye x pose x bg ----------
bsh_shape = dict(head_w=0.22, head_h=0.185, ears='cat_small', body_w=0.34, body_h=0.27)
rb_shape = dict(head_w=0.17, head_h=0.18, ears='cat_big', body_w=0.24, body_h=0.26)
items = []
k = 0
for bgname in ('beige', 'white'):
    for pname, pose in (('sit', dict(s=1.1, dy=0.02)), ('face', dict(s=1.7, dy=0.22))):
        for shname, shp in (('round', bsh_shape), ('slender', rb_shape)):
            for en, ec in (('orange', (235,150,40)), ('green', (120,180,80))):
                rng = np.random.default_rng(10000 + k)
                bg = bg_named(rng, bgname)
                sp = dict(base=(105,111,121), fur=0.06, fluff=0.02, eye=ec, eye_r=0.034, pupil='slit', nose=(70,55,60))
                sp.update(shp)
                img, _ = animal(rng, bg, sp, **pose)
                items.append(('%s_%s_%s_%s' % (bgname, pname, shname, en), img))
        k += 1
finish('p10', items)

# ---------- p11: dissection of Staffordshire / Leonberger drawings (all on grass) ----------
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
P = dict(s=1.1, dy=0.02)
add('st_plain', 11000, 'grass', animal, staf(chest=False, tongue=False, gloss=0.0), **P)
add('st_chest', 11000, 'grass', animal, staf(chest=True, tongue=False, gloss=0.0), **P)
add('st_tongue', 11000, 'grass', animal, staf(chest=False, tongue=True, gloss=0.0), **P)
add('st_gloss', 11000, 'grass', animal, staf(chest=False, tongue=False, gloss=0.10), **P)
add('st_all', 11000, 'grass', animal, staf(), **P)
add('st_all_longfur_drop', 11000, 'grass', animal, staf(fur=0.14, fluff=0.07, ears='drop', gloss=0.0), **P)
add('st_brindle_plain', 11000, 'grass', animal, staf(base=(95,62,40), pattern='brindle', second=(22,20,18), chest=False, tongue=False, gloss=0.0), **P)
add('st_chest_paws', 11000, 'grass', animal, staf(chest=False, layers=[('chest', WHITE), ('paws', WHITE), ('muzzle_area', WHITE)], tongue=False, gloss=0.0), **P)
L = dict(s=1.15, dy=0.03)
add('leo_full', 11001, 'grass', animal, leo(), **L)
add('leo_nomask', 11001, 'grass', animal, leo(layers=[], muzzle=dict(color=(175,120,65), w=0.085, h=0.07)), **L)
add('leo_sleek', 11001, 'grass', animal, leo(fur=0.04, fluff=0.012), **L)
add('leo_whitechest', 11001, 'grass', animal, leo(layers=[('chest', WHITE), ('ears', (45,32,25)), ('mask_big', (30,25,22))]), **L)
add('leo_tongue', 11001, 'grass', animal, leo(tongue=True), **L)
add('black_longfur_drop', 11001, 'grass', animal, leo(base=BLACK, layers=[], muzzle=dict(color=BLACK, w=0.085, h=0.07)), **L)
add('tawny_sleek_rose_nomask', 11001, 'grass', animal, leo(fur=0.04, fluff=0.012, ears='rose', layers=[], muzzle=dict(color=(175,120,65), w=0.085, h=0.07)), **L)
add('leo_small', 11001, 'grass', animal, leo(), s=0.75, dy=0.08)
finish('p11', items)
