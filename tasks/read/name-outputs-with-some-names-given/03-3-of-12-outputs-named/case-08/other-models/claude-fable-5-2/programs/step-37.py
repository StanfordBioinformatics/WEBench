# WHY: write 4 replication probe files with multiple random seeds for the Pom/Shiba/Wheaten units: p26/p27 = Pomeranian-typical vs Wheaten-typical drawings rendered with matched seeds on 4 backgrounds (2 seeds per file); p28/p29 = solid fluffy coats (cream, wheat, orange, red) x 4 seeds on grass (p28) and wood (p29). Only builds inputs; no network is run here.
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

RUFF = (248,222,175)
pom_typ = dict(base=(225,150,70), fur=0.14, fluff=0.09, ears='cat_small', head_w=0.17, head_h=0.16, body_w=0.34, body_h=0.28,
               layers=[('chest', RUFF)], eye=(25,20,15), eye_r=0.017, nose=(10,10,10), nose_r=0.02, nose_y=0.385,
               muzzle=dict(color=RUFF, w=0.05, h=0.04))
wheat_typ = dict(base=(240,228,200), fur=0.13, fluff=0.07, ears='none', head_w=0.18, head_h=0.19, body_w=0.29, body_h=0.26,
                 pattern='sable', second=(200,165,118), layers=[], eye=None, nose=(10,10,10), nose_r=0.03, nose_y=0.40,
                 muzzle=dict(color=(210,185,145), w=0.085, h=0.075))
for tag, seeds in (('p26', (26001, 26002)), ('p27', (27001, 27002))):
    items = []
    for bgname in ('grass', 'pavement', 'wood', 'beige'):
        for sd in seeds:
            for tn, sp in (('pomtyp', pom_typ), ('wheattyp', wheat_typ)):
                rng = np.random.default_rng(sd * 10 + {'grass': 0, 'pavement': 1, 'wood': 2, 'beige': 3}[bgname])
                bg = bg_named(rng, bgname)
                img, _ = animal(rng, bg, sp, s=1.1, dy=0.02)
                items.append(('%s_%s_seed%d' % (tn, bgname, sd), img))
    finish(tag, items)

cols = [('cream', (240,222,190)), ('wheat', (222,196,150)), ('orange', (225,150,70)), ('red', (200,115,50))]
for tag, bgname, seed0 in (('p28', 'grass', 28000), ('p29', 'wood', 29000)):
    items = []
    for k in range(4):
        for cn, base in cols:
            rng = np.random.default_rng(seed0 + k)
            bg = bg_named(rng, bgname)
            sp = dict(base=base, fur=0.14, fluff=0.08, ears='cat_small', head_w=0.18, head_h=0.17, body_w=0.32, body_h=0.27,
                      eye=(25,20,15), eye_r=0.017, nose=(10,10,10), nose_r=0.022, nose_y=0.39)
            img, _ = animal(rng, bg, sp, s=1.1, dy=0.02)
            items.append(('solid_%s_%s_seed%d' % (cn, bgname, k), img))
    finish(tag, items)
