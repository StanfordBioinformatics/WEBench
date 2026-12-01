# WHY: write probe file p33: pattern-conjunction probes for the dog trio on 4 backgrounds: black-and-tan Shiba pattern (sleek black, tan legs/eyebrows, white cheeks+chest, erect ears), black fluffy small-eared dog, red dog with white cheeks only and large erect ears, orange fluffy dog with cream chest ruff only and small ears. Only builds inputs; no network is run here.
import numpy as np, sys, json
sys.path.insert(0, '/work')
from render2 import *
from render2 import _tools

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

CREAMW = (245,236,218); BLACK = (28,27,28); TAN = (190,125,65)
S0, DY0 = 1.1, 0.02
def blacktan(rng, bg):
    sp = dict(base=BLACK, fur=0.05, fluff=0.015, ears='cat', head_w=0.20, head_h=0.17, body_w=0.27, body_h=0.25,
              layers=[('legs', TAN), ('paws', TAN), ('lower_face', CREAMW), ('chest', CREAMW)], muzzle=dict(color=CREAMW, w=0.07, h=0.055),
              eye=(25,20,15), eye_r=0.016, nose=(10,10,10), nose_r=0.022, nose_y=0.40)
    img, _ = animal(rng, bg, sp, s=S0, dy=DY0)
    X, Y, E, T, R = _tools(S0, 0.0, DY0)
    for cx in (0.43, 0.57):                       # tan eyebrow spots
        img[E(cx, 0.275, 0.022, 0.016) > 0] = rgb(TAN)
    return img
def blackfluffy(rng, bg):
    sp = dict(base=BLACK, fur=0.12, fluff=0.08, ears='cat_small', head_w=0.17, head_h=0.16, body_w=0.34, body_h=0.28, layers=[],
              eye=(60,40,25), eye_r=0.017, nose=(10,10,10), nose_r=0.02, nose_y=0.385)
    return animal(rng, bg, sp, s=S0, dy=DY0)[0]
def red_facewhite(rng, bg):
    sp = dict(base=(205,125,60), fur=0.05, fluff=0.015, ears='cat', head_w=0.20, head_h=0.17, body_w=0.27, body_h=0.25,
              layers=[('lower_face', CREAMW)], muzzle=dict(color=CREAMW, w=0.07, h=0.055),
              eye=(25,20,15), eye_r=0.016, nose=(10,10,10), nose_r=0.022, nose_y=0.40)
    return animal(rng, bg, sp, s=S0, dy=DY0)[0]
def orange_ruff(rng, bg):
    sp = dict(base=(225,150,70), fur=0.08, fluff=0.06, ears='cat_small', head_w=0.17, head_h=0.16, body_w=0.34, body_h=0.28,
              layers=[('chest', (248,222,175))], muzzle=dict(color=(225,150,70), w=0.05, h=0.04),
              eye=(25,20,15), eye_r=0.017, nose=(10,10,10), nose_r=0.02, nose_y=0.385)
    return animal(rng, bg, sp, s=S0, dy=DY0)[0]
items = []
for bi, bgname in enumerate(['grass', 'pavement', 'wood', 'beige']):
    for fn_name, fn in (('blacktan_shiba', blacktan), ('black_fluffy', blackfluffy), ('red_facewhite_bigears', red_facewhite), ('orange_ruff_smallears', orange_ruff)):
        rng = np.random.default_rng(33000 + bi)
        bg = bg_named(rng, bgname)
        items.append(('%s_%s' % (fn_name, bgname), fn(rng, bg)))
finish('p33', items)
