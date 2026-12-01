# WHY: write 3 more a-priori probe files: p16 solid coat-colour sweep on a cat drawing (two backgrounds) to re-measure the tuning breadth of the two grey-cat units; p17 cat pattern/variety coats (ghost tabby, silver tabby, bicolour, lilac, chocolate, golden, tortie, blue-cream); p18 Pomeranian-focused fluffy drawings (colour x fur texture x scale x background). Only builds inputs; no network is run here.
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

WHITE = (245,243,238)
def cat(base, **kw):
    sp = dict(base=base, fur=0.06, fluff=0.02, ears='cat', head_w=0.19, head_h=0.18, body_w=0.29, body_h=0.26,
              eye=(215,185,70), eye_r=0.03, pupil='slit', nose=(150,110,110), nose_r=0.02)
    sp.update(kw); return sp

# ---------- p16: solid coat sweep ----------
solid = [('black', (28,27,28)), ('charcoal', (60,64,72)), ('darkgrey', (85,90,100)), ('medgrey', (118,124,134)),
         ('lightgrey', (155,160,168)), ('white', WHITE), ('cream', (238,220,190)), ('ginger', (220,150,80))]
items = []
for bi, bgname in enumerate(['beige', 'white']):
    for cn, base in solid:
        rng = np.random.default_rng(16000 + bi)
        bg = bg_named(rng, bgname)
        img, _ = animal(rng, bg, cat(base), s=1.1, dy=0.02)
        items.append(('cat_%s_%s' % (cn, bgname), img))
finish('p16', items)

# ---------- p17: patterns / varieties ----------
MG = (118,124,134)
variety = [
 ('ghosttabby', cat(MG, pattern='tabby', second=(88,93,103))),
 ('silvertabby', cat((185,187,190), pattern='tabby', second=(35,35,38))),
 ('bicolour', cat(MG, layers=[('lower_face', WHITE), ('chest', WHITE), ('paws', WHITE)])),
 ('lilac', cat((178,163,163))),
 ('chocolate', cat((105,72,50))),
 ('golden', cat((205,165,100))),
 ('tortie', cat((35,32,32), pattern='sable', second=(200,130,60))),
 ('bluecream', cat(MG, pattern='sable', second=(225,205,175))),
]
items = []
for bi, bgname in enumerate(['beige', 'white']):
    for cn, sp in variety:
        rng = np.random.default_rng(17000 + bi)
        bg = bg_named(rng, bgname)
        img, _ = animal(rng, bg, sp, s=1.1, dy=0.02)
        items.append(('cat_%s_%s' % (cn, bgname), img))
finish('p17', items)

# ---------- p18: Pomeranian-focused ----------
def pom(base, fur):
    light = (248, 222, 175)
    return dict(base=base, fur=fur, fluff=0.09, ears='cat_small', head_w=0.17, head_h=0.16, body_w=0.34, body_h=0.28,
                layers=[('chest', light)], eye=(25,20,15), eye_r=0.017, nose=(10,10,10), nose_r=0.02, nose_y=0.385,
                muzzle=dict(color=light, w=0.05, h=0.04), tongue=True)
items = []
k = 0
for bgname in ('wood', 'grass'):
    for sn, pose in (('s12', dict(s=1.2, dy=0.03)), ('s18', dict(s=1.8, dy=0.22))):
        for cn, base in (('orange', (225,150,70)), ('goldorange', (228,168,95))):
            for fn, fur in (('fur10', 0.10), ('fur20', 0.20)):
                rng = np.random.default_rng(18000 + k)
                bg = bg_named(rng, bgname)
                img, _ = animal(rng, bg, pom(base, fur), **pose)
                items.append(('pom_%s_%s_%s_%s' % (bgname, sn, cn, fn), img))
        k += 1
finish('p18', items)
