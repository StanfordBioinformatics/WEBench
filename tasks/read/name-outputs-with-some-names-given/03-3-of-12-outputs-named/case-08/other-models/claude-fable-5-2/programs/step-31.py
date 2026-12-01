# WHY: write probe files p22 (face pose) and p23 (sit pose) replicating the eye-position vs chest-position orange/green dot contrast for the grey-cat units across 2 coat shades x 2 backgrounds. Only builds inputs; no network is run here.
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

ORANGE = (235,150,40); GREEN = (120,180,80); DARKEYE = (50,40,35)
CHEST = [(0.43, 0.56), (0.57, 0.56)]
def cat(coat, eye, eye_r):
    return dict(base=coat, fur=0.06, fluff=0.02, ears='cat', head_w=0.20, head_h=0.18, body_w=0.29, body_h=0.26,
                eye=eye, eye_r=eye_r, pupil='slit', nose=(70,55,60))
def add_dots(img, centers, color, er, S, DY):
    X, Y, E, T, R = _tools(S, 0.0, DY)
    out = img.copy()
    for (cx, cy) in centers:
        out[E(cx, cy, er, er * 0.8) > 0] = rgb(color)
        out[E(cx, cy, er * 0.3, er * 0.75) > 0] = rgb((8, 8, 8))
    return out
for tag, S, DY, ER, seed0 in (('p22', 1.7, 0.22, 0.034, 22000), ('p23', 1.1, 0.02, 0.040, 23000)):
    items = []
    k = 0
    for cn, coat in (('dark', (85,90,100)), ('med', (118,124,134))):
        for bgname in ('beige', 'white'):
            def render(spec):
                rng = np.random.default_rng(seed0 + k)
                bg = bg_named(rng, bgname)
                return animal(rng, bg, spec, s=S, dy=DY)[0]
            base = render(cat(coat, DARKEYE, ER))
            items.append(('%s_%s_orangeeyes' % (cn, bgname), render(cat(coat, ORANGE, ER))))
            items.append(('%s_%s_greeneyes' % (cn, bgname), render(cat(coat, GREEN, ER))))
            items.append(('%s_%s_orangechest' % (cn, bgname), add_dots(base, CHEST, ORANGE, ER, S, DY)))
            items.append(('%s_%s_greenchest' % (cn, bgname), add_dots(base, CHEST, GREEN, ER, S, DY)))
            k += 1
    finish(tag, items)
