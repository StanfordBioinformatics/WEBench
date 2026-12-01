# WHY: write two more a-priori probe files for the Pom/Shiba/Wheaten units: p14 standing side-view dogs (solid red sleek, red+white sleek, pale wheat shaggy, orange fluffy) on 4 backgrounds; p15 face close-ups (Shiba-like, solid red, wheat with/without eyes, orange/cream/white/black fluffy) on 2 backgrounds. Only builds inputs; no network is run here.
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

CREAMW = (245,236,218)
# ---------- p14: side views ----------
side_specs = [
 ('redsolid', dict(base=(205,125,60), fur=0.05, fluff=0.015, ears='prick', tail='curl', layers=[], body_h=0.14)),
 ('redwhite', dict(base=(205,125,60), fur=0.05, fluff=0.015, ears='prick', tail='curl', body_h=0.14,
                   layers=[('under', CREAMW), ('lower_legs', CREAMW), ('cheek', CREAMW), ('chest', CREAMW)])),
 ('wheatshaggy', dict(base=(222,196,150), fur=0.14, fluff=0.06, ears='none', tail='up', leg_w=0.042, body_h=0.16, pattern='sable', second=(198,168,122), eye=None)),
 ('orangefluffy', dict(base=(225,150,70), fur=0.14, fluff=0.08, ears='prick', tail='curl', leg_w=0.035, body_h=0.17)),
]
items = []
for bi, bgname in enumerate(['grass', 'pavement', 'wood', 'beige']):
    for cn, sp in side_specs:
        rng = np.random.default_rng(14000 + bi)
        bg = bg_named(rng, bgname)
        img, _ = side_animal(rng, bg, sp, s=1.05, dy=0.0)
        items.append(('side_%s_%s' % (cn, bgname), img))
finish('p14', items)

# ---------- p15: face close-ups ----------
def face(base, fluffy, white=False, eyes=True, ears='cat', muzzle=None, **kw):
    sp = dict(base=base, head_w=0.19, head_h=0.175, body_w=0.31, body_h=0.26, ears=ears,
              eye=((25,20,15) if eyes else None), eye_r=0.017, nose=(10,10,10), nose_r=0.024, nose_y=0.40)
    if fluffy: sp.update(fur=0.14, fluff=0.08)
    else: sp.update(fur=0.05, fluff=0.015)
    if white:
        sp.update(layers=[('lower_face', CREAMW), ('chest', CREAMW)], muzzle=dict(color=CREAMW, w=0.07, h=0.055))
    else:
        sp.update(layers=[], muzzle=dict(color=(muzzle if muzzle is not None else base), w=0.07, h=0.055))
    sp.update(kw); return sp
face_specs = [
 ('shibaface', face((205,125,60), False, white=True)),
 ('redsolidface', face((205,125,60), False)),
 ('wheatface_noeyes', face((222,196,150), True, eyes=False, ears='none', pattern='sable', second=(198,168,122), muzzle=(205,180,140))),
 ('wheatface_eyes', face((222,196,150), True, eyes=True, ears='none', pattern='sable', second=(198,168,122), muzzle=(205,180,140))),
 ('orangefluffyface', face((225,150,70), True, ears='cat_small')),
 ('creamfluffyface', face((240,222,190), True, ears='cat_small')),
 ('whitefluffyface', face((245,243,238), True, ears='cat_small')),
 ('blackfluffyface', face((28,27,28), True, ears='cat_small')),
]
items = []
for bi, bgname in enumerate(['wood', 'grass']):
    for cn, sp in face_specs:
        rng = np.random.default_rng(15000 + bi)
        bg = bg_named(rng, bgname)
        img, _ = animal(rng, bg, sp, s=1.7, dy=0.22)
        items.append(('%s_%s' % (cn, bgname), img))
finish('p15', items)
