# WHY: write probe file p21 for the grey-cat units: same grey cat face with dark eyes, orange eyes, green eyes, or the same eye-sized orange/green dots placed on the background corners or on the chest instead of at the eyes (two backgrounds). Tests whether the relative orange/green effect on units 9 vs 11 is specific to the eye position. Only builds inputs; no network is run here.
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
S, DY = 1.7, 0.22
def cat(eye, eye_r=0.034):
    return dict(base=(105,111,121), fur=0.06, fluff=0.02, ears='cat', head_w=0.20, head_h=0.18, body_w=0.29, body_h=0.26,
                eye=eye, eye_r=eye_r, pupil='slit', nose=(70,55,60))
def add_dots(img, centers, color, er=0.034):
    X, Y, E, T, R = _tools(S, 0.0, DY)
    out = img.copy()
    for (cx, cy) in centers:
        out[E(cx, cy, er, er * 0.8) > 0] = rgb(color)
        out[E(cx, cy, er * 0.3, er * 0.75) > 0] = rgb((8, 8, 8))
    return out
BGPOS = [(0.276, 0.135), (0.724, 0.135)]
CHEST = [(0.43, 0.56), (0.57, 0.56)]
items = []
for bi, bgname in enumerate(['beige', 'white']):
    def render(spec):
        rng = np.random.default_rng(21000 + bi)
        bg = bg_named(rng, bgname)
        return animal(rng, bg, spec, s=S, dy=DY)[0]
    base = render(cat(DARKEYE))
    items.append(('darkeyes_%s' % bgname, base))
    items.append(('orangeeyes_%s' % bgname, render(cat(ORANGE))))
    items.append(('greeneyes_%s' % bgname, render(cat(GREEN))))
    items.append(('orange_bgdots_%s' % bgname, add_dots(base, BGPOS, ORANGE)))
    items.append(('green_bgdots_%s' % bgname, add_dots(base, BGPOS, GREEN)))
    items.append(('orange_chestdots_%s' % bgname, add_dots(base, CHEST, ORANGE)))
    items.append(('green_chestdots_%s' % bgname, add_dots(base, CHEST, GREEN)))
    items.append(('orangeeyes_big_%s' % bgname, render(cat(ORANGE, eye_r=0.048))))
finish('p21', items)
def ascii(p):
    chars = " .:-=+*#%@"
    L = p.mean(-1)
    for r in range(0, 64, 2):
        print(''.join(chars[min(9, int(L[r, c] * 10))] for c in range(64)))
P = np.load('/work/pics_p21.npy')
print('orange_bgdots_beige'); ascii(P[3])
print('pixel check bg dot (row 6, cols 5..10):', np.round(P[3][6, 5:11] * 255).astype(int).tolist())
print('pixel check chest dot (row 52, cols 22..27):', np.round(P[5][52, 22:28] * 255).astype(int).tolist())
