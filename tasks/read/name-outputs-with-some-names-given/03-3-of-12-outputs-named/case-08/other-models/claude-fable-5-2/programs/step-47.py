# WHY: write probe file p32: full-frame fur textures with no animal shape (8 colours x smooth/shaggy). By the anchor-validated logic that blank scenes drive the unit whose breed has that coat colour (white -> Ragdoll, dark -> grey cats), this tests which of units 1/2/7 owns wheat/beige fur and which owns orange fur. Only builds inputs; no network is run here.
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

cols = [('white', (245,243,238)), ('cream', (240,222,190)), ('wheat', (222,196,150)), ('tan', (195,155,105)),
        ('gold', (215,170,105)), ('orange', (225,150,70)), ('red', (200,115,50)), ('brown', (130,85,50))]
items = []
for ti, tn in enumerate(['smooth', 'shaggy']):
    for cn, c in cols:
        rng = np.random.default_rng(32000 + ti)
        if tn == 'smooth':
            img = tex_color(rng, c, 0.03, 0.03, 0.05)
        else:
            img = tex_color(rng, c, 0.12, 0.10, 0.06)
            dark = tex_color(rng, tuple(int(v * 0.82) for v in c), 0.12, 0.10, 0.06)
            m = sm_noise(rng, 2.5) > 0.3
            img[m] = dark[m]
        items.append(('fullframe_%s_%s' % (cn, tn), img))
finish('p32', items)
