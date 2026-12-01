# WHY: summarize passes 1-4 (plain reading of EXECUTE outputs, no fitting) and build targeted probe families (cats: coat x mask x body colour; dogs: pattern x coat x background; texture checks). No network is run here.
import numpy as np, json, sys
sys.path.insert(0, '/work')
import stim
from scipy import ndimage as ndi
np.set_printoptions(precision=1, suppress=True, linewidth=250)
meta = json.load(open('/work/meta1.json'))
d = np.load('/work/pass_1.npz'); print('keys', list(d.keys()))
rows = []; labs = []
for k, nm in enumerate(['b01', 'b02', 'b03', 'b04'], 1):
    L = np.load(f'/work/pass_{k}.npz')['source__outputs']; rows.append(L); labs += meta[nm]
L = np.concatenate(rows); 
Z = L - L.mean(1, keepdims=True); Z = Z - Z.mean(0, keepdims=True)
print('unit means over 64 stimuli', L.mean(0))
for i, lb in enumerate(labs):
    o = np.argsort(-L[i])[:3]; oz = np.argsort(-Z[i])[:3]
    print(f'{lb:28s} raw top: ' + ' '.join(f'{u}:{L[i,u]:.1f}' for u in o) + '   | centered top: ' + ' '.join(f'{u}:{Z[i,u]:.1f}' for u in oz))

code = r'''
import numpy as np, sys
sys.path.insert(0, '/work')
import stim
from scipy import ndimage as ndi
R = stim.R
def aniso(rng, sy, sx):
    n = ndi.gaussian_filter(rng.standard_normal((R, R)), (sy, sx), mode='reflect')
    return n / n.std()
def bg2(name, rng):
    if name == 'grassT':
        b = stim.make_bg('grass', rng)
        return b * (1 + 0.16 * stim.nz(rng, 2.5))[..., None]
    if name == 'indoorT':
        b = stim.make_bg('indoor', rng)
        return b * (1 + 0.10 * stim.nz(rng, 2.5))[..., None]
    return stim.make_bg(name, rng)
def render(P, bg, seed, blur=2.0):
    rng = np.random.default_rng(seed)
    b = bg2(bg, rng)
    A, al = stim.animal(P, rng)
    if P.get('strand', 0):
        A = np.clip(A * (1 + P['strand'] * aniso(rng, 9, 1.8))[..., None], 0, 255)
    return stim.compose(b, [(A, al)], rng, blur=blur)
def render_bg(bg, seed):
    rng = np.random.default_rng(seed)
    return stim.compose(bg2(bg, rng), [], rng)
def blob2(col, bg, seed, shaggy=False, cx=0.5, cy=0.56, rx=0.3, ry=0.27):
    rng = np.random.default_rng(seed)
    b = bg2(bg, rng)
    if shaggy:
        Nf = stim.nz(rng, 5.0); m = stim.ell_mask(cx, cy, rx, ry, 0.0, 0.006, 0.3, Nf)
        t = 1 + 0.16 * stim.nz(rng, 3.5) + 0.14 * aniso(rng, 9, 1.8) + 0.08 * stim.nz(rng, 18)
    else:
        m = stim.ell_mask(cx, cy, rx, ry, 0.0, 0.006, 0.0, None)
        t = 1 + 0.025 * stim.nz(rng, 1.5) + 0.08 * stim.nz(rng, 18)
    A = np.empty((R, R, 3)); A[:] = np.asarray(col, float)
    A = np.clip(A * t[..., None], 0, 255)
    return stim.compose(b, [(A, m)], rng)
SHAGGY = dict(fluff=0.3, fluff_sigma=5.0, tex=0.16, tex_sigma=3.5, strand=0.14)
def dogG1(pattern, coat):
    W = stim.WHITE; K = (30, 28, 28); BR = (150, 100, 60); CR = (235, 215, 180); OR = (200, 120, 50)
    if coat == 'smooth':
        P = dict(hw=1.2, hh=0.98, bw=1.45, ears='rose', fluff=0.0, tex=0.03, nose=stim.BLACK, nose_w=0.2, eye=(40, 30, 25))
    else:
        P = dict(hw=1.05, hh=1.0, bw=1.3, ears='drop', ear_l=0.9, nose=stim.BLACK, eye=(30, 25, 22)); P.update(SHAGGY)
    if pattern == 'white':
        P.update(body=W, ear=(228, 200, 190) if coat == 'smooth' else (225, 215, 200))
    elif pattern == 'white_blackpatch':
        P.update(body=W, ear=K, patches=[(0.5, -0.15, 0.5, 0.55, K, 'head'), (-0.55, 2.3, 0.7, 0.8, K, 'body')])
    elif pattern == 'white_brownpatch':
        P.update(body=W, ear=BR, patches=[(0.5, -0.15, 0.5, 0.55, BR, 'head'), (-0.55, 2.3, 0.7, 0.8, BR, 'body')])
    elif pattern == 'black':
        P.update(body=K, ear=K, nose=(10, 10, 10), eye=(70, 50, 35))
    elif pattern == 'black_white':
        P.update(body=K, ear=K, chest=W, chest_w=0.6, blaze=W, blaze_w=0.25, muzzle=W, leg=W)
    elif pattern == 'cream':
        P.update(body=CR, ear=(205, 180, 140))
    elif pattern == 'white_blackspeck':
        P.update(body=W, ear=K, speck=(K, 0.2, 2.5))
    elif pattern == 'white_orangespeck':
        P.update(body=W, ear=OR, speck=(OR, 0.2, 2.5))
    else:
        raise ValueError(pattern)
    return P
PATTERNS = ['white', 'white_blackpatch', 'white_brownpatch', 'black', 'black_white', 'cream', 'white_blackspeck', 'white_orangespeck']
def cat(coat, mask, body, extra=None):
    bodies = {'white': (243, 238, 228), 'cream': (232, 215, 185), 'tan': (195, 172, 140), 'dtan': (160, 135, 110)}
    masks = {'dark': (55, 38, 30), 'mid': (125, 105, 95), 'none': None}
    bc = bodies[body]; mc = masks[mask]
    P = dict(body=bc, head=bc, ears='point', eye=stim.BLUE, pupil='slit')
    if coat == 'sleek':
        P.update(fluff=0.0, tex=0.03, hw=1.0, bw=1.1, ear_h=1.15)
    else:
        P.update(fluff=0.28, fluff_sigma=5.0, tex=0.15, tex_sigma=3.5, strand=0.10, hw=1.12, bw=1.45, ear_h=0.75,
                 ruff=tuple(min(255, c + 8) for c in bc), ruff_v=0.7, ruff_w=1.3, ruff_h=1.05)
    if mc is not None:
        P.update(mask=mc, mask_w=0.72, mask_h=0.66, ear=mc, nose=tuple(int(c * 0.7) for c in mc), leg=mc, tail=mc)
    else:
        P.update(ear=tuple(int(c * 0.92) for c in bc), nose=stim.PINK)
    if extra:
        P.update(extra)
    return P
V = {'sit': dict(cx=0.5, cy=0.28, s=0.15), 'face': dict(cx=0.5, cy=0.47, s=0.3), 'half': dict(cx=0.5, cy=0.36, s=0.2)}
'''
open('/work/stim2.py', 'w').write(code)
import stim2
meta2 = {}
def save(name, imgs, labels):
    X = np.stack([stim.to_x(im) for im in imgs]).astype(np.float64)
    assert X.shape == (len(labels), 12288) and len(labels) <= 16 and np.abs(X).max() <= 2.01
    np.save(f'/work/{name}.npy', X); meta2[name] = labels
    np.save(f'/work/{name}_img.npy', np.stack(imgs).astype(np.float32))
# cat family: 16 combos
combos = [(c, m, b) for c in ('sleek', 'fluffy') for m in ('dark', 'mid', 'none') for b in ('white', 'cream', 'tan') if not (m == 'none' and b == 'tan')]
assert len(combos) == 16
imgs = []; labs = []
for i, (c, m, b) in enumerate(combos):
    P = stim2.cat(c, m, b); P.update(stim2.V['sit']); imgs.append(stim2.render(P, 'indoor', 1000 + i)); labs.append(f'CAT|{c}|{m}|{b}|sit|indoor')
save('c01', imgs, labs)
imgs = []; labs = []
for i, (c, m, b) in enumerate(combos):
    P = stim2.cat(c, m, b); P.update(stim2.V['face']); imgs.append(stim2.render(P, 'indoor2', 1100 + i)); labs.append(f'CAT|{c}|{m}|{b}|face|indoor2')
save('c02', imgs, labs)
# dog G1 family
for bn, bg, sd in [('g01', 'grassT', 1200), ('g02', 'indoor', 1300)]:
    imgs = []; labs = []
    for i, (pt, ct) in enumerate([(p, c) for p in stim2.PATTERNS for c in ('smooth', 'shaggy')]):
        P = stim2.dogG1(pt, ct); P.update(stim2.V['sit']); imgs.append(stim2.render(P, bg, sd + i)); labs.append(f'DOG|{pt}|{ct}|sit|{bg}')
    save(bn, imgs, labs)
# texture checks
imgs = []; labs = []
for j, bg in enumerate(['indoor', 'indoorT', 'grass', 'grassT']):
    imgs.append(stim2.render_bg(bg, 1400 + j)); labs.append(f'BG|{bg}')
k = 0
for nm, col, bgs in [('white', stim.WHITE, ('indoor', 'grassT')), ('black', (30, 28, 28), ('indoor', 'grassT')), ('wheat', stim.WHEAT, ('grassT',)), ('orange', stim.ORANGE, ('grassT',))]:
    for bg in bgs:
        for sh in (False, True):
            imgs.append(stim2.blob2(col, bg, 1420 + k, shaggy=sh)); labs.append(f'BLOB2|{nm}|{"shaggy" if sh else "smooth"}|{bg}'); k += 1
save('t01', imgs, labs)
json.dump(meta2, open('/work/meta2.json', 'w'))
for nm in meta2:
    I = np.load(f'/work/{nm}_img.npy'); print(nm, len(meta2[nm]), 'pix mean', np.round(I.mean((1, 2, 3))).astype(int))
I = np.load('/work/g01_img.npy'); print(meta2['g01'][3]); print(stim.ascii(I[3]))
I = np.load('/work/c01_img.npy'); print(meta2['c01'][8]); print(stim.ascii(I[8]))
