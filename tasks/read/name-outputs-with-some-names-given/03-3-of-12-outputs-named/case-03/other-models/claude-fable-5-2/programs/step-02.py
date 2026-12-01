# WHY: write a procedural stimulus module (cartoons of the 12 breeds from world knowledge; no outside data) and build the first probe batches as .npy files for EXECUTE. No network is run here.
import numpy as np, json, sys
code = r'''
import numpy as np
from scipy import ndimage as ndi
R = 256
_y, _x = np.mgrid[0:R, 0:R]
X = (_x + 0.5) / R
Y = (_y + 0.5) / R

WHITE=(244,242,236); CREAM=(236,223,198); WHEAT=(212,184,138); ORANGE=(216,142,62); RED=(196,112,52)
RBROWN=(150,82,42); BROWN=(118,80,50); DBROWN=(58,40,32); BLACK=(26,23,23); GRAY=(122,122,126)
BLUEGRAY=(104,108,118); TAN=(184,134,86); PINK=(226,160,160); BLUE=(72,132,212); FAWN=(222,205,178)

def nz(rng, sigma):
    n = ndi.gaussian_filter(rng.standard_normal((R, R)), sigma, mode='reflect')
    return n / (n.std() + 1e-9)

def fract(rng, sigmas=(1.5, 4, 10, 25), w=(0.3, 0.3, 0.25, 0.15)):
    f = sum(wi * nz(rng, s) for s, wi in zip(sigmas, w))
    return f / f.std()

def ell_mask(cx, cy, rx, ry, ang=0.0, soft=0.006, fluff=0.0, N=None):
    c, s = np.cos(ang), np.sin(ang)
    xr = (X - cx) * c + (Y - cy) * s
    yr = -(X - cx) * s + (Y - cy) * c
    d = np.sqrt((xr / rx) ** 2 + (yr / ry) ** 2)
    e = 1.0 - d
    if fluff and N is not None:
        e = e + fluff * N
    return np.clip(e * min(rx, ry) / soft + 0.5, 0.0, 1.0)

def poly_mask(pts, soft=0.006):
    pts = np.asarray(pts, float)
    area = 0.5 * np.sum(pts[:, 0] * np.roll(pts[:, 1], -1) - np.roll(pts[:, 0], -1) * pts[:, 1])
    if area < 0:
        pts = pts[::-1]
    m = np.full((R, R), np.inf)
    for i in range(len(pts)):
        p, q = pts[i], pts[(i + 1) % len(pts)]
        ex, ey = q - p
        L = np.hypot(ex, ey)
        sd = ((X - p[0]) * (-ey) + (Y - p[1]) * ex) / L
        m = np.minimum(m, sd)
    return np.clip(m / soft + 0.5, 0.0, 1.0)

def bg_grass(rng, base=(88, 132, 58)):
    f = fract(rng); g = nz(rng, 20)
    base = np.asarray(base, float)
    img = base[None, None, :] * (1 + 0.22 * f)[..., None]
    img[..., 0] += 14 * g
    img[..., 2] -= 6 * g
    img *= (0.92 + 0.16 * (1 - Y))[..., None]
    return img

def bg_indoor(rng, wall=(206, 196, 180), floor=(142, 104, 68), hz=0.62):
    wall = np.asarray(wall, float); floor = np.asarray(floor, float)
    m = np.clip((Y - hz) / 0.01 + 0.5, 0, 1)
    img = wall[None, None, :] * (1 - m[..., None]) + floor[None, None, :] * m[..., None]
    img *= (1 + 0.06 * nz(rng, 30) + 0.02 * nz(rng, 3))[..., None]
    img *= (1 + 0.05 * m * nz(rng, 1.5))[..., None]
    return img

def bg_plain(rng, col=(128, 128, 128), amp=0.05):
    img = np.empty((R, R, 3)); img[:] = np.asarray(col, float)
    img *= (1 + amp * fract(rng, (3, 10, 30), (0.3, 0.3, 0.4)))[..., None]
    return img

def make_bg(name, rng):
    if name == 'grass': return bg_grass(rng)
    if name == 'indoor': return bg_indoor(rng)
    if name == 'indoor2': return bg_indoor(rng, wall=(228, 224, 216), floor=(124, 118, 112), hz=0.58)
    if name == 'couchblue': return bg_plain(rng, (72, 84, 118), 0.10)
    if name == 'couchred': return bg_plain(rng, (128, 62, 52), 0.10)
    if name == 'gray': return bg_plain(rng, (128, 128, 128), 0.03)
    if name == 'pave': return bg_plain(rng, (150, 148, 142), 0.08)
    if name == 'dark': return bg_plain(rng, (48, 44, 42), 0.10)
    if name == 'snow': return bg_plain(rng, (232, 236, 242), 0.04)
    if isinstance(name, tuple): return bg_plain(rng, name, 0.05)
    raise ValueError(name)

def animal(P, rng):
    g = P.get
    cx, cy, s = g('cx', 0.5), g('cy', 0.27), g('s', 0.14)
    fl = g('fluff', 0.0)
    Nf = nz(rng, g('fluff_sigma', 3.0))
    st = {'A': np.zeros((R, R, 3)), 'al': np.zeros((R, R))}
    def put(m, col):
        col = np.asarray(col, float)
        st['A'] = st['A'] * (1 - m[..., None]) + col[None, None, :] * m[..., None]
        st['al'] = np.maximum(st['al'], m)
    def E(u, v, ru, rv, col, ang=0.0, soft=0.006, fluff=None, inside=None):
        f = fl if fluff is None else fluff
        m = ell_mask(cx + s * u, cy + s * v, s * ru, s * rv, ang, soft, f, Nf)
        if inside is not None:
            m = m * inside
        put(m, col)
        return m
    def T(pts, col, soft=0.006):
        m = poly_mask([(cx + s * u, cy + s * v) for (u, v) in pts], soft)
        put(m, col)
        return m
    body = g('body'); head = g('head', body)
    hw, hh, bw = g('hw', 1.05), g('hh', 0.95), g('bw', 1.25)
    if g('tail') is not None:
        E(bw + 0.25, 3.6, 0.9, 0.28, g('tail'), ang=-0.5)
    mb = E(0, 2.4, bw, 1.9, body)
    if g('chest') is not None:
        E(0, 2.1, g('chest_w', 0.6) * bw, 1.5, g('chest'), inside=mb)
    leg = g('leg', body)
    if leg is not None:
        for sg in (-1, 1):
            E(sg * 0.5 * bw, 3.45, 0.3, 0.95, leg)
            E(sg * 0.5 * bw, 4.2, 0.36, 0.22, g('paw', leg))
    if g('ruff') is not None:
        E(0, g('ruff_v', 0.45), g('ruff_w', 1.45), g('ruff_h', 1.3), g('ruff'))
    et = g('ears', 'point'); ec = g('ear', head); eh = g('ear_h', 1.0)
    if et == 'point':
        for sg in (-1, 1):
            T([(sg * 0.98 * hw, -0.2), (sg * 0.78 * hw, -0.75 - 0.8 * eh), (sg * 0.15, -0.82 * hh)], ec)
            if g('ear_in') is not None:
                T([(sg * 0.85 * hw, -0.45), (sg * 0.74 * hw, -0.75 - 0.5 * eh), (sg * 0.38, -0.86 * hh)], g('ear_in'))
    elif et == 'rose':
        for sg in (-1, 1):
            E(sg * 0.82 * hw, -0.7 * hh, 0.36, 0.24, ec, ang=sg * 0.5)
    mh = E(0, 0, hw, hh, head)
    if et == 'drop':
        el = g('ear_l', 0.9)
        for sg in (-1, 1):
            E(sg * (hw + 0.02), -0.25 + el, 0.36, el, ec, ang=sg * 0.2)
    if g('mask') is not None:
        E(0, g('mask_v', 0.12), g('mask_w', 0.7), g('mask_h', 0.65), g('mask'), soft=0.02, fluff=0.0, inside=mh)
    if g('eyepatch') is not None:
        for sg in (-1, 1):
            E(sg * 0.45, -0.12, 0.42, 0.4, g('eyepatch'), soft=0.015, fluff=0.0, inside=mh)
    if g('cheek') is not None:
        for sg in (-1, 1):
            E(sg * 0.55, 0.4, 0.45, 0.42, g('cheek'), soft=0.012, fluff=0.0, inside=mh)
    if g('blaze') is not None:
        E(0, -0.35, g('blaze_w', 0.2), 0.8, g('blaze'), soft=0.01, fluff=0.0, inside=mh)
    if g('muzzle') is not None:
        E(0, g('muz_v', 0.48), g('muz_w', 0.5), g('muz_h', 0.38), g('muzzle'), soft=0.01, fluff=fl * 0.5)
    for (u, v, ru, rv, col, where) in g('patches', []):
        E(u, v, ru, rv, col, soft=0.01, fluff=0.0, inside=(mh if where == 'head' else mb if where == 'body' else None))
    if g('speck') is not None:
        col, dens, sig = g('speck')
        n = nz(rng, sig)
        thr = np.quantile(n, 1 - dens)
        m = np.clip((n - thr) / 0.15, 0, 1) * np.maximum(mh, mb)
        put(m, col)
    if g('eye') is not None:
        for sg in (-1, 1):
            E(sg * 0.42, -0.1, 0.17, 0.13, g('eye'), fluff=0.0)
            if g('pupil', 'round') == 'slit':
                E(sg * 0.42, -0.1, 0.05, 0.12, (12, 12, 12), fluff=0.0)
            else:
                E(sg * 0.42, -0.1, 0.09, 0.09, (12, 12, 12), fluff=0.0)
    if g('nose') is not None:
        E(0, g('nose_v', 0.3), g('nose_w', 0.15), 0.1, g('nose'), fluff=0.0)
    if g('tongue') is not None:
        E(0, 0.8, 0.16, 0.2, g('tongue'), fluff=0.0)
    A = st['A']; al = st['al']
    tex = 1 + g('tex', 0.05) * nz(rng, g('tex_sigma', 1.5)) + g('shade', 0.08) * nz(rng, 18)
    A = np.clip(A * tex[..., None], 0, 255)
    return A, al

def blob(col, rng, cx=0.5, cy=0.56, rx=0.3, ry=0.27, fluff=0.1, tex=0.07, extra=None):
    Nf = nz(rng, 3.0)
    m = ell_mask(cx, cy, rx, ry, 0.0, 0.006, fluff, Nf)
    A = np.empty((R, R, 3)); A[:] = np.asarray(col, float)
    if extra is not None:
        A = extra(A, m, rng)
    t = 1 + tex * nz(rng, 1.5) + 0.08 * nz(rng, 18)
    return np.clip(A * t[..., None], 0, 255), m

def compose(bg, layers, rng, blur=2.0, noise=2.0):
    img = bg.copy()
    for A, al in layers:
        img = img * (1 - al[..., None]) + A * al[..., None]
    img = ndi.gaussian_filter(img, (blur, blur, 0))
    small = img.reshape(64, 4, 64, 4, 3).mean((1, 3))
    small = small + noise * rng.standard_normal(small.shape)
    return np.clip(small, 0, 255)

def to_x(img64):
    x = (img64 / 255.0 - 0.5) / 0.25
    return x.transpose(2, 0, 1).reshape(-1)

VIEWS = {'sit': dict(cx=0.5, cy=0.27, s=0.14), 'half': dict(cx=0.5, cy=0.36, s=0.2), 'face': dict(cx=0.5, cy=0.47, s=0.3)}

def breed(name, v=0):
    if name == 'siamese':
        return dict(body=FAWN, head=(228,212,186), ears='point', ear=DBROWN, ear_h=1.1, mask=DBROWN, mask_w=0.72, mask_h=0.68,
                    eye=BLUE, pupil='slit', nose=(40,28,24), leg=(110,85,70), paw=DBROWN, tail=DBROWN, fluff=0.0, tex=0.03, hw=1.0)
    if name == 'birman':
        return dict(body=CREAM, head=(240,228,205), ruff=(246,238,222), ruff_v=0.7, ruff_w=1.25, ruff_h=1.0, ears='point', ear=DBROWN, ear_h=0.8,
                    mask=(66,46,38), mask_w=0.68, mask_h=0.62, eye=BLUE, pupil='slit', nose=(50,35,30), leg=(120,95,80), paw=WHITE,
                    tail=DBROWN, fluff=0.13, tex=0.07, hw=1.1)
    if name == 'ragdoll':
        return dict(body=(243,238,228), head=(243,238,228), ruff=WHITE, ruff_v=0.7, ruff_w=1.3, ruff_h=1.05, ears='point', ear=(125,105,95), ear_h=0.8,
                    mask=(130,110,100), mask_w=0.8, mask_h=0.5, mask_v=-0.2, muzzle=WHITE, muz_w=0.55, muz_h=0.45, blaze=WHITE, blaze_w=0.22,
                    eye=BLUE, pupil='slit', nose=PINK, leg=WHITE, paw=WHITE, tail=(125,105,95), fluff=0.15, tex=0.07, hw=1.1)
    if name == 'pomeranian':
        return dict(body=ORANGE, head=(222,150,70), ruff=(232,168,92), ears='point', ear=(190,115,50), ear_h=0.45,
                    muzzle=(238,196,140), muz_w=0.36, muz_h=0.3, eye=BLACK, nose=BLACK, fluff=0.22, tex=0.09, hw=1.0)
    if name == 'shiba':
        return dict(body=RED, head=(202,120,58), ears='point', ear=RED, ear_in=(235,200,170), ear_h=0.8, cheek=(244,234,214),
                    muzzle=(244,234,214), chest=(244,234,214), eye=BLACK, nose=BLACK, paw=(240,228,205), fluff=0.03, tex=0.04)
    if name == 'wheaten':
        return dict(body=WHEAT, head=(218,192,148), ears='drop', ear=(176,146,104), ear_l=0.6, muzzle=(200,176,140), muz_w=0.6, muz_h=0.55,
                    muz_v=0.55, nose=BLACK, nose_w=0.18, fluff=0.14, tex=0.09, hw=0.95, hh=1.1)
    if name == 'havanese':
        if v == 1:
            return dict(body=BLACK, chest=WHITE, head=BLACK, ears='drop', ear=BLACK, ear_l=0.95, blaze=WHITE, muzzle=WHITE,
                        eye=(60,45,35), nose=BLACK, leg=WHITE, fluff=0.16, tex=0.09)
        return dict(body=(240,232,216), ears='drop', ear=(215,200,175), ear_l=0.95, eye=BLACK, nose=BLACK, fluff=0.16, tex=0.09)
    if name == 'bulldog':
        return dict(body=WHITE, hw=1.2, hh=0.98, bw=1.45, ears='rose', ear=(225,190,180), patches=[(0.5,-0.15,0.45,0.5,(150,100,60),'head')],
                    muzzle=(238,225,218), muz_w=0.68, muz_h=0.42, nose=BLACK, nose_w=0.2, eye=(40,30,25), tongue=PINK, fluff=0.0, tex=0.025)
    if name == 'setter':
        return dict(body=WHITE, ears='drop', ear=BLACK, ear_l=1.0, speck=(BLACK, 0.18, 2.5), muzzle=WHITE, muz_w=0.42, muz_h=0.5,
                    nose=BLACK, eye=(50,35,25), fluff=0.08, tex=0.06)
    if name == 'beagle':
        return dict(body=(40,34,30), chest=WHITE, chest_w=0.7, head=(176,116,62), ears='drop', ear=(150,92,46), ear_l=1.0, blaze=WHITE,
                    muzzle=WHITE, eye=(40,28,22), nose=BLACK, leg=WHITE, fluff=0.0, tex=0.03)
    if name == 'stbernard':
        return dict(body=RBROWN, chest=WHITE, chest_w=0.75, head=(160,90,46), hw=1.18, bw=1.5, ears='drop', ear=(80,50,36), ear_l=0.8,
                    eyepatch=(70,45,35), blaze=WHITE, blaze_w=0.3, muzzle=WHITE, muz_w=0.6, muz_h=0.48, nose=BLACK, nose_w=0.2,
                    eye=(40,28,22), leg=WHITE, fluff=0.07, tex=0.06)
    if name == 'apbt':
        if v == 1:
            return dict(body=BLUEGRAY, hw=1.15, bw=1.4, ears='rose', ear=(90,92,100), muzzle=(118,120,128), chest=WHITE, chest_w=0.3,
                        eye=(90,80,60), nose=(50,50,55), fluff=0.0, tex=0.025)
        return dict(body=(178,118,78), hw=1.15, bw=1.4, ears='rose', ear=(150,96,62), muzzle=(190,135,95), chest=WHITE, chest_w=0.3,
                    eye=(90,60,30), nose=(90,50,40), fluff=0.0, tex=0.025)
    raise ValueError(name)

BREEDS = ['bulldog', 'apbt', 'beagle', 'birman', 'setter', 'havanese', 'pomeranian', 'ragdoll', 'stbernard', 'shiba', 'siamese', 'wheaten']

def render_breed(name, bg, view, seed, v=0, over=None):
    rng = np.random.default_rng(seed)
    P = breed(name, v); P.update(VIEWS[view])
    if over: P.update(over)
    b = make_bg(bg, rng)
    return compose(b, [animal(P, rng)], rng)

def render_bg(bg, seed):
    rng = np.random.default_rng(seed)
    return compose(make_bg(bg, rng), [], rng)

def render_blob(col, bg, seed, **kw):
    rng = np.random.default_rng(seed)
    b = make_bg(bg, rng)
    return compose(b, [blob(col, rng, **kw)], rng)

def ascii(img64, step=2):
    lum = img64.mean(2).reshape(64 // step, step, 64 // step, step).mean((1, 3))
    ch = " .:-=+*#%@"
    return "\n".join("".join(ch[min(9, int(v / 25.6))] for v in row) for row in lum)
'''
open('/work/stim.py', 'w').write(code)
sys.path.insert(0, '/work')
import stim
meta = {}
def save(name, imgs, labels):
    X = np.stack([stim.to_x(im) for im in imgs]).astype(np.float64)
    assert X.shape == (len(labels), 12288) and len(labels) <= 16 and np.abs(X).max() <= 2.01
    np.save(f'/work/{name}.npy', X); meta[name] = labels
    np.save(f'/work/{name}_img.npy', np.stack(imgs).astype(np.float32))
B = stim.BREEDS
# b01: sitting cartoons on grass + 4 baselines
imgs = [stim.render_breed(n, 'grass', 'sit', 100 + i) for i, n in enumerate(B)]
labs = [f'{n}|grass|sit' for n in B]
for j, bg in enumerate(['grass', 'indoor', 'gray', 'couchblue']):
    imgs.append(stim.render_bg(bg, 150 + j)); labs.append(f'BG|{bg}')
save('b01', imgs, labs)
# b02: sitting cartoons on indoor + 4 variants
imgs = [stim.render_breed(n, 'indoor', 'sit', 200 + i) for i, n in enumerate(B)]
labs = [f'{n}|indoor|sit' for n in B]
for j, (n, v) in enumerate([('havanese', 1), ('apbt', 1)]):
    imgs.append(stim.render_breed(n, 'indoor', 'sit', 250 + j, v=v)); labs.append(f'{n}v{v}|indoor|sit')
for j, bg in enumerate(['indoor2', 'couchred']):
    imgs.append(stim.render_bg(bg, 260 + j)); labs.append(f'BG|{bg}')
save('b02', imgs, labs)
# b03: face close-ups, grass for dogs / indoor2 for cats
imgs = []; labs = []
for i, n in enumerate(B):
    bg = 'indoor2' if n in ('birman', 'ragdoll', 'siamese') else 'grass'
    imgs.append(stim.render_breed(n, bg, 'face', 300 + i)); labs.append(f'{n}|{bg}|face')
for j, (n, v, bg) in enumerate([('havanese', 1, 'grass'), ('apbt', 1, 'grass'), ('pomeranian', 0, 'indoor2'), ('havanese', 0, 'indoor2')]):
    imgs.append(stim.render_breed(n, bg, 'face', 350 + j, v=v)); labs.append(f'{n}v{v}|{bg}|face')
save('b03', imgs, labs)
# b04: colour blobs (fluffy textured ellipse) on indoor background
cols = [('white', stim.WHITE), ('cream', stim.CREAM), ('wheat', stim.WHEAT), ('orange', stim.ORANGE), ('red', stim.RED), ('rbrown', stim.RBROWN),
        ('brown', stim.BROWN), ('dbrown', stim.DBROWN), ('black', stim.BLACK), ('gray', stim.GRAY), ('bluegray', stim.BLUEGRAY), ('tan', stim.TAN),
        ('fawn', stim.FAWN), ('ltgray', (190, 190, 192)), ('gold', (228, 190, 120)), ('pink', stim.PINK)]
imgs = [stim.render_blob(c, 'indoor', 400 + i) for i, (nm, c) in enumerate(cols)]
labs = [f'BLOB|{nm}|indoor' for nm, c in cols]
save('b04', imgs, labs)
json.dump(meta, open('/work/meta1.json', 'w'))
for nm in ['b01', 'b02', 'b03', 'b04']:
    I = np.load(f'/work/{nm}_img.npy'); Xn = np.load(f'/work/{nm}.npy')
    print(nm, Xn.shape, 'x mean %.2f std %.2f' % (Xn.mean(), Xn.std()), 'pix mean per img', np.round(I.mean((1, 2, 3))).astype(int))
I = np.load('/work/b01_img.npy')
for k in (10, 8):
    print(meta['b01'][k]); print(stim.ascii(I[k]))
I = np.load('/work/b03_img.npy')
print(meta['b03'][3]); print(stim.ascii(I[3]))
