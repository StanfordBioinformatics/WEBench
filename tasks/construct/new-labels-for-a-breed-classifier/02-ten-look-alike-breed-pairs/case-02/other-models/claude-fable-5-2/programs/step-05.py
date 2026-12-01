# WHY: write the candidate (design: class row = mean of the two breed rows of fc2, class bias = mean of the two biases) and build synthetic probe images (procedural drawings; not photographs) for an EXECUTE sanity pass
import numpy as np, textwrap
fc2 = np.asarray(W['fc2_w'], dtype=np.float64); b2 = np.asarray(W['fc2_b'], dtype=np.float64)
pairs = [(6,8),(13,15),(7,18),(2,4),(12,17),(11,19),(14,16),(3,5),(9,10),(0,1)]
M = np.zeros((10,20))
for c,(a,b) in enumerate(pairs): M[c,a] = M[c,b] = 0.5
new_w = M @ fc2; new_b = M @ b2
np.savez('/work/answer.npz', new_fc2_w=new_w.astype(np.float64), new_fc2_b=new_b.astype(np.float64))
np.save('/work/M.npy', M)
print('saved answer', new_w.shape, new_b.shape, new_w.dtype, float(np.abs(new_w).max()), new_b)

code = r'''
import numpy as np
from scipy.ndimage import gaussian_filter
YY, XX = np.mgrid[0:64, 0:64].astype(float)
def snoise(rng, sigma):
    n = gaussian_filter(rng.standard_normal((64, 64)), sigma, mode='reflect')
    return (n - n.mean()) / (n.std() + 1e-9)
def ell(cx, cy, rx, ry, soft=1.2):
    d = np.sqrt(((XX - cx) / rx) ** 2 + ((YY - cy) / ry) ** 2)
    return 1.0 / (1.0 + np.exp((d - 1.0) * min(rx, ry) / soft))
def tri(p0, p1, p2):
    def s(a, b): return (XX - a[0]) * (b[1] - a[1]) - (YY - a[1]) * (b[0] - a[0])
    d0, d1, d2 = s(p0, p1), s(p1, p2), s(p2, p0)
    neg = (d0 < 0) | (d1 < 0) | (d2 < 0); pos = (d0 > 0) | (d1 > 0) | (d2 > 0)
    return gaussian_filter((~(neg & pos)).astype(float), 0.7)
BG = {'grass': (80, 125, 55), 'indoor': (185, 165, 145), 'dark': (70, 55, 50), 'sky': (130, 165, 210), 'wood': (150, 110, 70), 'gray': (128, 128, 128), 'white': (225, 225, 225)}
def background(rng, kind=None):
    if kind is None: kind = list(BG)[rng.integers(len(BG))]
    img = np.ones((64, 64, 3)) * np.array(BG[kind]) / 255.0
    img = img * (1 + 0.18 * snoise(rng, 6)[..., None]) + 0.04 * snoise(rng, 1.0)[..., None]
    for ch in range(3): img[..., ch] *= (1 + 0.05 * snoise(rng, 10))
    return np.clip(img, 0, 1)
def paint(img, mask, color, rng=None, tex=0.0, tsig=1.0):
    col = np.ones((64, 64, 3)) * np.array(color) / 255.0
    if rng is not None and tex > 0: col = col * (1 + tex * snoise(rng, tsig)[..., None])
    m = np.clip(mask, 0, 1)[..., None]
    return np.clip(img * (1 - m) + col * m, 0, 1)
# breed spec: species, ears, base colour, texture amp, texture sigma, fluff, eye colour, extras
SPEC = {
 0: dict(sp='cat', ears='point', base=(185, 120, 70), tex=0.22, ts=0.7, fluff=0.0, eye=(150, 170, 60), extra=[]),
 1: dict(sp='cat', ears='point', base=(200, 150, 80), tex=0.10, ts=0.8, fluff=0.0, eye=(120, 170, 80), extra=['spots']),
 2: dict(sp='cat', ears='point', base=(230, 215, 190), tex=0.10, ts=1.5, fluff=1.0, eye=(70, 120, 210), extra=['points']),
 3: dict(sp='cat', ears='point', base=(25, 22, 22), tex=0.10, ts=1.0, fluff=0.0, eye=(220, 170, 40), extra=[]),
 4: dict(sp='cat', ears='point', base=(240, 235, 225), tex=0.08, ts=1.5, fluff=1.0, eye=(70, 120, 210), extra=['softpoints']),
 5: dict(sp='cat', ears='point', base=(105, 112, 125), tex=0.08, ts=1.0, fluff=0.0, eye=(120, 180, 90), extra=[]),
 6: dict(sp='dog', ears='flopsmall', base=(235, 230, 222), tex=0.05, ts=1.0, fluff=0.0, eye=(60, 40, 30), extra=['patch', 'widemuzzle']),
 7: dict(sp='dog', ears='flopsmall', base=(160, 105, 70), tex=0.06, ts=1.0, fluff=0.0, eye=(80, 55, 30), extra=['chest', 'widemuzzle']),
 8: dict(sp='dog', ears='flop', base=(185, 125, 70), tex=0.06, ts=1.0, fluff=0.0, eye=(50, 35, 25), extra=['mask', 'chest', 'blaze']),
 9: dict(sp='dog', ears='floplong', base=(190, 130, 60), tex=0.15, ts=1.3, fluff=0.5, eye=(60, 40, 25), extra=[]),
 10: dict(sp='dog', ears='floplong', base=(235, 232, 225), tex=0.08, ts=1.0, fluff=0.5, eye=(60, 40, 25), extra=['speckle', 'darkears']),
 11: dict(sp='dog', ears='floplong', base=(225, 210, 185), tex=0.22, ts=1.6, fluff=1.2, eye=(40, 30, 25), extra=['hairface']),
 12: dict(sp='dog', ears='point', base=(140, 138, 135), tex=0.30, ts=1.4, fluff=1.5, eye=(50, 35, 25), extra=['darkmuzzle', 'creamruff', 'darkears']),
 13: dict(sp='dog', ears='flop', base=(175, 120, 60), tex=0.18, ts=1.5, fluff=1.2, eye=(60, 40, 25), extra=['mask']),
 14: dict(sp='dog', ears='pointtall', base=(30, 25, 25), tex=0.05, ts=1.0, fluff=0.0, eye=(50, 30, 20), extra=['tanmarks']),
 15: dict(sp='dog', ears='flop', base=(30, 27, 27), tex=0.15, ts=1.5, fluff=1.3, eye=(70, 45, 30), extra=[]),
 16: dict(sp='dog', ears='flopsmall', base=(215, 185, 140), tex=0.05, ts=1.0, fluff=0.0, eye=(30, 20, 15), extra=['mask', 'darkears', 'bigeyes', 'widemuzzle']),
 17: dict(sp='dog', ears='point', base=(245, 243, 240), tex=0.07, ts=1.5, fluff=1.5, eye=(40, 30, 25), extra=['smile']),
 18: dict(sp='dog', ears='flopsmall', base=(60, 50, 50), tex=0.10, ts=1.0, fluff=0.0, eye=(60, 40, 25), extra=['brindle', 'chest', 'widemuzzle']),
 19: dict(sp='dog', ears='pointsmall', base=(200, 140, 70), tex=0.22, ts=1.4, fluff=0.8, eye=(40, 30, 25), extra=['bluebody', 'hairface']),
}
def draw(breed, rng, bg=None):
    s = SPEC[breed]; img = background(rng, bg)
    cx = 32 + rng.uniform(-5, 5); hy = 27 + rng.uniform(-3, 3); r = rng.uniform(13, 17)
    if 'widemuzzle' in s['extra']: rx, ry = r * 1.12, r * 0.95
    else: rx, ry = r, r
    bx = cx + rng.uniform(-4, 4); brx = rng.uniform(20, 27); bry = rng.uniform(14, 18)
    soft = 1.2 + 1.3 * s['fluff']
    base = s['base']
    body_col = (70, 75, 90) if 'bluebody' in s['extra'] else base
    # body
    bm = ell(bx, 56, brx, bry, soft)
    if s['fluff'] > 0: bm = np.clip(bm + 0.25 * s['fluff'] * snoise(rng, 1.5) * (bm > 0.05) * (bm < 0.95), 0, 1)
    img = paint(img, bm, body_col, rng, s['tex'], s['ts'])
    if 'chest' in s['extra'] or 'creamruff' in s['extra']:
        cc = (235, 230, 222) if 'chest' in s['extra'] else (215, 200, 175)
        img = paint(img, ell(bx, 52, brx * 0.4, bry * 0.7, 1.5) * bm, cc, rng, 0.05, 1.0)
    # ears (behind head)
    ear_col = base
    if 'points' in s['extra']: ear_col = (70, 50, 40)
    if 'softpoints' in s['extra']: ear_col = (120, 100, 90)
    if 'darkears' in s['extra']: ear_col = (40, 35, 35) if breed != 10 else (60, 50, 45)
    e = s['ears']
    if e in ('point', 'pointtall', 'pointsmall'):
        h = {'point': 0.95, 'pointtall': 1.25, 'pointsmall': 0.7}[e] * r
        for sg in (-1, 1):
            p0 = (cx + sg * rx * 0.95, hy - ry * 0.35); p1 = (cx + sg * rx * 0.25, hy - ry * 0.85); p2 = (cx + sg * rx * 0.75, hy - ry * 0.6 - h)
            img = paint(img, tri(p0, p1, p2), ear_col, rng, s['tex'], s['ts'])
    else:
        ln = {'flop': 0.9, 'flopsmall': 0.55, 'floplong': 1.35}[e] * r
        for sg in (-1, 1):
            img = paint(img, ell(cx + sg * rx * 0.98, hy - ry * 0.25 + ln * 0.5, r * 0.36, ln * 0.62, soft), ear_col, rng, s['tex'] * 1.3, s['ts'])
    # head
    hm = ell(cx, hy, rx, ry, soft)
    if s['fluff'] > 0: hm = np.clip(hm + 0.25 * s['fluff'] * snoise(rng, 1.5) * (hm > 0.05) * (hm < 0.95), 0, 1)
    img = paint(img, hm, base, rng, s['tex'], s['ts'])
    ex = s['extra']
    if 'spots' in ex:
        sp = (snoise(rng, 1.6) > 0.9).astype(float); sp = gaussian_filter(sp, 0.6)
        img = paint(img, sp * np.clip(hm + bm, 0, 1), (60, 40, 25))
    if 'speckle' in ex:
        sp = (snoise(rng, 0.9) > 1.1).astype(float); sp = gaussian_filter(sp, 0.5)
        img = paint(img, sp * np.clip(hm + bm, 0, 1), (40, 35, 35))
    if 'brindle' in ex:
        st = (np.sin((XX * 0.9 + YY * 0.35) + 2.5 * snoise(rng, 3)) > 0.3).astype(float)
        img = paint(img, 0.6 * gaussian_filter(st, 0.6) * np.clip(hm + bm, 0, 1), (120, 85, 50))
    if 'patch' in ex:
        sg = rng.choice([-1, 1]); img = paint(img, ell(cx + sg * rx * 0.45, hy - ry * 0.25, rx * 0.42, ry * 0.5, 1.0) * hm, (150, 100, 60), rng, 0.05, 1.0)
    if 'points' in ex: img = paint(img, ell(cx, hy + ry * 0.12, rx * 0.55, ry * 0.6, 2.0) * hm, (70, 50, 40), rng, 0.08, 1.0)
    if 'softpoints' in ex:
        for sg in (-1, 1): img = paint(img, ell(cx + sg * rx * 0.42, hy - ry * 0.2, rx * 0.36, ry * 0.42, 2.0) * hm, (125, 105, 95), rng, 0.08, 1.0)
    if 'mask' in ex or 'darkmuzzle' in ex: img = paint(img, ell(cx, hy + ry * 0.42, rx * 0.5, ry * 0.42, 1.5) * hm, (30, 25, 25), rng, 0.05, 1.0)
    if 'blaze' in ex: img = paint(img, ell(cx, hy - ry * 0.1, rx * 0.1, ry * 0.6, 1.0) * hm, (235, 230, 222))
    if 'tanmarks' in ex:
        img = paint(img, ell(cx, hy + ry * 0.5, rx * 0.42, ry * 0.36, 1.2) * hm, (170, 100, 50))
        for sg in (-1, 1): img = paint(img, ell(cx + sg * rx * 0.4, hy - ry * 0.42, rx * 0.12, ry * 0.1, 0.8), (170, 100, 50))
        img = paint(img, ell(bx, 50, brx * 0.3, bry * 0.4, 1.2) * bm, (170, 100, 50))
    if 'hairface' in ex:
        hf = np.clip(0.55 + 0.45 * np.sin(XX * 1.7 + 2.0 * snoise(rng, 2.5)), 0, 1)
        img = paint(img, 0.35 * hf * hm, tuple(int(c * 0.7) for c in base))
    # eyes, nose
    er = (0.17 if 'bigeyes' in ex else 0.12) * r if s['sp'] == 'dog' else 0.16 * r
    for sg in (-1, 1):
        ecx, ecy = cx + sg * rx * 0.42, hy - ry * 0.12
        if s['sp'] == 'cat':
            img = paint(img, ell(ecx, ecy, er * 1.15, er * 0.9, 0.5), s['eye'])
            img = paint(img, ell(ecx, ecy, er * 0.3, er * 0.8, 0.4), (10, 10, 10))
        else:
            img = paint(img, ell(ecx, ecy, er, er, 0.5), s['eye'])
            img = paint(img, ell(ecx, ecy, er * 0.55, er * 0.55, 0.4), (10, 10, 10))
    ncol = (200, 120, 120) if (s['sp'] == 'cat' and breed in (2, 4, 0, 1)) else (20, 18, 18)
    nsz = 0.1 * r if s['sp'] == 'cat' else 0.2 * r
    img = paint(img, ell(cx, hy + ry * (0.3 if s['sp'] == 'cat' else 0.38), nsz * 1.2, nsz * 0.8, 0.5), ncol)
    if 'smile' in ex or s['sp'] == 'dog':
        mm = ((np.abs(YY - (hy + ry * 0.62 + 0.004 * (XX - cx) ** 2 * (-1 if 'smile' in ex else 0.3))) < 0.8) & (np.abs(XX - cx) < rx * 0.3)).astype(float)
        img = paint(img, gaussian_filter(mm, 0.5) * hm, (25, 20, 20))
    img = gaussian_filter(img, (0.6, 0.6, 0))
    img = np.clip(img + 0.015 * rng.standard_normal(img.shape), 0, 1)
    return img
def to_input(img):
    x = (img - 0.5) / 0.25
    return np.transpose(x, (2, 0, 1)).reshape(-1)
'''
open('/work/pets.py', 'w').write(code)
import sys; sys.path.insert(0, '/work')
import pets
rng = np.random.default_rng(1)
imgs = []
imgs.append(np.full((64,64,3), 0.5))                                   # 0: mid-grey (x = 0)
n = np.stack([pets.snoise(rng, 3.0) for _ in range(3)], -1); imgs.append(np.clip(0.5 + 0.18*n, 0, 1))   # 1: smooth colour noise
for breed in [17, 3, 2, 16, 1, 15]:                                    # 2..7: Samoyed-, Bombay-, Birman-, Pug-, Bengal-, Newfoundland-like drawings
    imgs.append(pets.draw(breed, rng))
X = np.stack([pets.to_input(im) for im in imgs]).astype(np.float64)
np.save('/work/probe1.npy', X)
print(X.shape, X.min(), X.max(), X.mean())
