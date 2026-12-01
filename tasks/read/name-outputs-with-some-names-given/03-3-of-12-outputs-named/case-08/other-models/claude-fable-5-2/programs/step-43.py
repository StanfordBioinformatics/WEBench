# WHY: write probe file p31: anchor-based validation of the eye-colour cue. A colour-pointed cat (face pose and sit pose, two backgrounds) with blue, green, orange or dark eyes; prediction if the network uses eye colour: the named blue-eyed breeds' units (0 Birman, 3 Ragdoll) and unit 4 respond more with blue eyes than with orange/green. Only builds inputs; no network is run here.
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
eyes = [('blue', (80,130,210)), ('green', (120,180,80)), ('orange', (235,150,40)), ('dark', (50,40,35))]
items = []
k = 0
for pn, pose in (('face', dict(s=1.7, dy=0.22)), ('sit', dict(s=1.1, dy=0.02))):
    for bgname in ('beige', 'white'):
        for en, ec in eyes:
            rng = np.random.default_rng(31000 + k)
            bg = bg_named(rng, bgname)
            sp = dict(base=(235,222,198), fur=0.05, fluff=0.03, ears='cat', head_w=0.19, head_h=0.18, body_w=0.29, body_h=0.26,
                      layers=[('face_center', SEAL), ('ears', SEAL), ('paws', SEAL)], eye=ec, eye_r=0.034, pupil='slit', nose=(60,45,45))
            img, _ = animal(rng, bg, sp, **pose)
            items.append(('pointed_%s_%s_%seyes' % (pn, bgname, en), img))
        k += 1
finish('p31', items)
