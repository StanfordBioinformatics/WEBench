# WHY: write probe file p30: an anchor-based validation of the fur-texture manipulation. A colour-pointed cat drawn with 4 levels of fur-texture amplitude on 4 backgrounds; prediction if the manipulation behaves like coat length: the named long-haired units (0 Birman, 3 Ragdoll) gain relative to unit 4 (short-haired Siamese candidate) as texture increases. Only builds inputs; no network is run here.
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

SEAL = (68,48,40)
items = []
for bi, bgname in enumerate(['beige', 'white', 'darksofa', 'blue']):
    for fur in (0.03, 0.08, 0.15, 0.22):
        rng = np.random.default_rng(30000 + bi)
        bg = bg_named(rng, bgname)
        sp = dict(base=(235,222,198), fur=fur, fluff=0.03, ears='cat', head_w=0.19, head_h=0.18, body_w=0.29, body_h=0.26,
                  layers=[('face_center', SEAL), ('ears', SEAL), ('paws', SEAL)], eye=(70,120,200), eye_r=0.028, pupil='slit', nose=(60,45,45))
        img, _ = animal(rng, bg, sp, s=1.1, dy=0.02)
        items.append(('pointed_%s_fur%.2f' % (bgname, fur), img))
finish('p30', items)
