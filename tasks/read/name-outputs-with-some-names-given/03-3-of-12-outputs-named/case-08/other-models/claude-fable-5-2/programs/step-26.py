# WHY: write two more a-priori probe files for the grey-cat units 9/11: p19 coat-surface conditions (smooth, rough fur, sheen highlights, luminance-matched uniform lightening, silver-tip speckle, ghost stripes, dark blotches) on two backgrounds; p20 one-factor shape sweeps (ear size, head width, body width, scale). Only builds inputs; no network is run here.
import numpy as np, sys, json
sys.path.insert(0, '/work')
from render2 import *
from render2 import _tools, _pattern

def animal5(rng, bg, spec, s=1.0, dx=0.0, dy=0.0):
    X, Y, E, T, R = _tools(s, dx, dy)
    hw = spec.get('head_w', 0.19); hh = spec.get('head_h', 0.18)
    bw = spec.get('body_w', 0.30); bh = spec.get('body_h', 0.26)
    fluff = spec.get('fluff', 0.025); fur = spec.get('fur', 0.08)
    body = E(0.5, 0.66, bw, bh); head = E(0.5, 0.34, hw, hh)
    m = (np.maximum(body, head) + fluff * sm_noise(rng, 0.8 * s)) > 0
    ek = spec.get('ears', 'cat')
    if ek == 'cat':
        ears = T((0.34, 0.27), (0.38, 0.09), (0.48, 0.20)) | T((0.66, 0.27), (0.62, 0.09), (0.52, 0.20))
    elif ek == 'cat_big':
        ears = T((0.31, 0.30), (0.35, 0.03), (0.49, 0.19)) | T((0.69, 0.30), (0.65, 0.03), (0.51, 0.19))
    elif ek == 'cat_huge':
        ears = T((0.28, 0.32), (0.32, -0.03), (0.495, 0.19)) | T((0.72, 0.32), (0.68, -0.03), (0.505, 0.19))
    elif ek == 'cat_small':
        ears = T((0.33, 0.26), (0.35, 0.13), (0.44, 0.19)) | T((0.67, 0.26), (0.65, 0.13), (0.56, 0.19))
    else:
        ears = np.zeros(m.shape, dtype=bool)
    m = m | ears
    def col(c, f=None):
        f = fur if f is None else f
        return tex_color(rng, c, f, f * 0.8, 0.04, s_fine=0.6 * s, s_mid=2.0 * s)
    c = col(spec['base'])
    sp = _pattern(rng, spec, X, Y, s)
    if sp is not None:
        c2 = col(spec.get('second', (0, 0, 0)))
        c[sp] = c2[sp]
    shade = 1.0 - 0.25 * np.clip(Y - 0.3, 0, 1)
    c = c * shade[..., None]
    add = np.zeros(m.shape)
    if spec.get('sheen', 0) > 0:
        band = np.exp(-((Y - 0.50 - 0.25 * (X - 0.5)) / 0.045) ** 2) * (body > 0) \
             + np.exp(-((Y - 0.25) / 0.03) ** 2 - ((X - 0.5) / 0.09) ** 2) * (head > 0)
        add = add + spec['sheen'] * band
    if spec.get('lighten', 0) > 0:
        add = add + spec['lighten']
    if spec.get('speckle', 0) > 0:
        add = add + spec['speckle'] * np.clip(sm_noise(rng, 0.5 * s), 0, None)
    c = c + add[..., None]
    img = bg.copy()
    img[m] = c[m]
    eye = spec.get('eye', (30, 25, 20))
    er = spec.get('eye_r', 0.028); ey = spec.get('eye_y', 0.32); ex = spec.get('eye_dx', 0.07)
    if eye is not None:
        e = (E(0.5 - ex, ey, er, er * 0.8) > 0) | (E(0.5 + ex, ey, er, er * 0.8) > 0)
        img[e] = rgb(eye)
        p = (E(0.5 - ex, ey, er * 0.3, er * 0.75) > 0) | (E(0.5 + ex, ey, er * 0.3, er * 0.75) > 0)
        img[p] = rgb((8, 8, 8))
    nose = spec.get('nose', (40, 25, 25))
    if nose is not None:
        nr = spec.get('nose_r', 0.022)
        img[E(0.5, spec.get('nose_y', 0.40), nr, nr * 0.75) > 0] = rgb(nose)
    return img, m, float(add[m].mean())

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

DG = (90, 95, 105)
def cat(**kw):
    sp = dict(base=DG, fur=0.06, fluff=0.02, ears='cat', head_w=0.19, head_h=0.18, body_w=0.29, body_h=0.26,
              eye=(215,185,70), eye_r=0.03, nose=(150,110,110), nose_r=0.02)
    sp.update(kw); return sp

# ---------- p19: coat surface ----------
items = []
for bi, bgname in enumerate(['beige', 'white']):
    def render(spec):
        rng = np.random.default_rng(19000 + bi)
        bg = bg_named(rng, bgname)
        return animal5(rng, bg, spec, s=1.1, dy=0.02)
    img, _, _ = render(cat()); items.append(('plain_%s' % bgname, img))
    img, _, _ = render(cat(fur=0.02)); items.append(('smooth_%s' % bgname, img))
    img, _, _ = render(cat(fur=0.16)); items.append(('rough_%s' % bgname, img))
    img, _, mean_add = render(cat(sheen=0.20)); items.append(('sheen_%s' % bgname, img))
    img, _, ma2 = render(cat(lighten=mean_add)); items.append(('lighten_%s' % bgname, img))
    img, _, ma3 = render(cat(speckle=mean_add / 0.399)); items.append(('speckle_%s' % bgname, img))
    img, _, _ = render(cat(pattern='tabby', second=(65,69,78))); items.append(('ghoststripes_%s' % bgname, img))
    img, _, _ = render(cat(pattern='sable', second=(65,69,78))); items.append(('blotches_%s' % bgname, img))
    print(bgname, 'mean added luminance: sheen %.4f lighten %.4f speckle %.4f' % (mean_add, ma2, ma3))
finish('p19', items)

# ---------- p20: shape sweeps ----------
items = []
def render(spec, **pose):
    rng = np.random.default_rng(20000)
    bg = bg_named(rng, 'beige')
    p = dict(s=1.1, dy=0.02); p.update(pose)
    return animal5(rng, bg, spec, **p)[0]
items.append(('base', render(cat())))
for ek in ('none', 'cat_small', 'cat_big', 'cat_huge'):
    items.append(('ears_%s' % ek, render(cat(ears=ek))))
for hw in (0.155, 0.17, 0.21, 0.235):
    items.append(('headw_%.3f' % hw, render(cat(head_w=hw))))
for bw in (0.22, 0.255, 0.325, 0.36):
    items.append(('bodyw_%.3f' % bw, render(cat(body_w=bw))))
items.append(('scale_1.4', render(cat(), s=1.4, dy=0.12)))
items.append(('scale_1.8', render(cat(), s=1.8, dy=0.24)))
items.append(('scale_2.3', render(cat(), s=2.3, dy=0.34)))
finish('p20', items)
