# WHY: write two more a-priori designed probe files for the Pom/Shiba/Wheaten units: p12 (erect ears x visible eyes x coat type x background) and p13 (white-marking location x soft/sharp fur edge x background). Adds a soft-edge (alpha matte) variant of the renderer. Only builds inputs; no network is run here.
import numpy as np, sys, json
sys.path.insert(0, '/work')
import render2
from render2 import *
from render2 import _tools, _pattern

def animal3(rng, bg, spec, s=1.0, dx=0.0, dy=0.0):
    X, Y, E, T, R = _tools(s, dx, dy)
    hw = spec.get('head_w', 0.19); hh = spec.get('head_h', 0.18)
    bw = spec.get('body_w', 0.30); bh = spec.get('body_h', 0.26)
    fluff = spec.get('fluff', 0.025); fur = spec.get('fur', 0.08)
    body = E(0.5, 0.66, bw, bh); head = E(0.5, 0.34, hw, hh)
    field = np.maximum(body, head) + fluff * sm_noise(rng, 0.8 * s)
    soft = spec.get('soft')
    if soft is None:
        alpha = (field > 0).astype(np.float64)
    else:
        alpha = np.clip(0.5 + field / (2.0 * soft), 0.0, 1.0)
    ek = spec.get('ears', 'cat')
    if ek == 'cat':
        ears = T((0.34, 0.27), (0.38, 0.09), (0.48, 0.20)) | T((0.66, 0.27), (0.62, 0.09), (0.52, 0.20))
    elif ek == 'cat_small':
        ears = T((0.33, 0.26), (0.35, 0.13), (0.44, 0.19)) | T((0.67, 0.26), (0.65, 0.13), (0.56, 0.19))
    else:
        ears = np.zeros(alpha.shape, dtype=bool)
    alpha = np.maximum(alpha, ears.astype(np.float64))
    def col(c, f=None):
        f = fur if f is None else f
        return tex_color(rng, c, f, f * 0.8, 0.04, s_fine=0.6 * s, s_mid=2.0 * s)
    c = col(spec['base'])
    sp = _pattern(rng, spec, X, Y, s)
    if sp is not None:
        c2 = col(spec.get('second', (0, 0, 0)))
        c[sp] = c2[sp]
    regions = {
        'lower_face': E(0.5, 0.45, 0.16, 0.10) > 0,
        'chest': E(0.5, 0.66, 0.10, 0.17) > 0,
        'ruff': E(0.5, 0.67, 0.17, 0.21) > 0,
    }
    for reg, color in spec.get('layers', []):
        msk = regions[reg]
        c2 = col(color)
        c[msk] = c2[msk]
    shade = 1.0 - 0.25 * np.clip(Y - 0.3, 0, 1)
    c = c * shade[..., None]
    img = bg * (1 - alpha[..., None]) + c * alpha[..., None]
    mz = spec.get('muzzle')
    if mz is not None:
        mm = (E(0.5, 0.415, mz.get('w', 0.075), mz.get('h', 0.06)) > 0)
        cm = col(mz['color']) * shade[..., None]
        img[mm] = cm[mm]
    eye = spec.get('eye', (30, 25, 20))
    er = spec.get('eye_r', 0.028); ey = spec.get('eye_y', 0.32); ex = spec.get('eye_dx', 0.07)
    if eye is not None:
        e = (E(0.5 - ex, ey, er, er * 0.8) > 0) | (E(0.5 + ex, ey, er, er * 0.8) > 0)
        img[e] = rgb(eye)
    nose = spec.get('nose', (40, 25, 25))
    if nose is not None:
        nr = spec.get('nose_r', 0.022)
        img[E(0.5, spec.get('nose_y', 0.40), nr, nr * 0.75) > 0] = rgb(nose)
    return img, alpha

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
# ---------- p12: ears x eyes x coat x bg ----------
def coatA(ears, eyes):   # Shiba-like: red, sleek, white lower face + chest
    return dict(base=(205,125,60), fur=0.05, fluff=0.015, head_w=0.19, head_h=0.17, body_w=0.29, body_h=0.25,
                layers=[('lower_face', CREAMW), ('chest', CREAMW)], muzzle=dict(color=CREAMW, w=0.07, h=0.055),
                nose=(10,10,10), nose_r=0.022, nose_y=0.40, eye=((25,20,15) if eyes else None), eye_r=0.017, ears=('cat' if ears else 'none'))
def coatB(ears, eyes):   # Wheaten-like: pale wheat, shaggy, solid
    return dict(base=(222,196,150), fur=0.14, fluff=0.07, pattern='sable', second=(198,168,122), head_w=0.19, head_h=0.18, body_w=0.29, body_h=0.26,
                layers=[], muzzle=dict(color=(205,180,140), w=0.085, h=0.075),
                nose=(10,10,10), nose_r=0.028, nose_y=0.40, eye=((25,20,15) if eyes else None), eye_r=0.017, ears=('cat' if ears else 'none'))
items = []
k = 0
for bgname in ('grass', 'pavement'):
    for cn, cf in (('redwhite', coatA), ('wheat', coatB)):
        for ears in (0, 1):
            for eyes in (0, 1):
                rng = np.random.default_rng(12000 + k)
                bg = bg_named(rng, bgname)
                img, _ = animal3(rng, bg, cf(ears, eyes), s=1.1, dy=0.02)
                items.append(('%s_%s_%s_%s' % (bgname, cn, 'ears' if ears else 'noears', 'eyes' if eyes else 'noeyes'), img))
        k += 1
finish('p12', items)

# ---------- p13: white location x soft/sharp edge x bg ----------
items = []
k = 0
for bgname in ('wood', 'grass'):
    for tn, tex in (('sharp', dict(fluff=0.015, soft=None)), ('soft', dict(fluff=0.03, soft=0.22))):
        for wn, lay, mzc in (('none', [], (215,135,62)), ('ruff', [('ruff', CREAMW)], (215,135,62)),
                             ('face', [('lower_face', CREAMW)], CREAMW), ('both', [('lower_face', CREAMW), ('ruff', CREAMW)], CREAMW)):
            rng = np.random.default_rng(13000 + k)
            bg = bg_named(rng, bgname)
            sp = dict(base=(215,135,62), fur=0.08, head_w=0.19, head_h=0.17, body_w=0.30, body_h=0.26, ears='cat_small',
                      layers=lay, muzzle=dict(color=mzc, w=0.07, h=0.055), nose=(10,10,10), nose_r=0.022, nose_y=0.40, eye=(25,20,15), eye_r=0.017)
            sp.update(tex)
            img, _ = animal3(rng, bg, sp, s=1.1, dy=0.02)
            items.append(('%s_%s_%s' % (bgname, tn, wn), img))
    k += 1
finish('p13', items)

def ascii(p):
    chars = " .:-=+*#%@"
    L = p.mean(-1)
    for r in range(0, 64, 2):
        print(''.join(chars[min(9, int(L[r, c] * 10))] for c in range(64)))
P = np.load('/work/pics_p13.npy')
print('p13[7] wood soft both'); ascii(P[7])
