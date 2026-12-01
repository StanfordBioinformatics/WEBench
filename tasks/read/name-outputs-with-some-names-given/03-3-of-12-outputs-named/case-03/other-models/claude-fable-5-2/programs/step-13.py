# WHY: build one-factor-at-a-time probe batches for the cat units (1/3/7), prototypes, an eye/ear cat-vs-dog test, bulldog variants and a dark-fraction sweep; also print functional correlations of units over passes 1-9 (plain analysis of EXECUTE outputs). No network is run here.
import numpy as np, json, sys
sys.path.insert(0, '/work')
import stim, stim2
np.set_printoptions(precision=2, suppress=True, linewidth=250)
L = np.concatenate([np.load(f'/work/pass_{k}.npz')['source__outputs'] for k in range(1, 10)])
Z = L - L.mean(1, keepdims=True)
print('functional corr of row-centered logits over', len(L), 'stimuli'); print(np.corrcoef(Z.T))

code = r'''
import numpy as np, sys
sys.path.insert(0, '/work')
import stim, stim2
_orig_ell = stim.ell_mask
_state = {'soft': 0.0}
def _ell(cx, cy, rx, ry, ang=0.0, soft=0.006, fluff=0.0, N=None):
    if fluff and _state['soft'] > 0:
        soft = max(soft, _state['soft'])
    return _orig_ell(cx, cy, rx, ry, ang, soft, fluff, N)
stim.ell_mask = _ell
def render(P, bg, seed, blur=2.0):
    _state['soft'] = P.get('edge_soft', 0.0)
    try:
        return stim2.render(P, bg, seed, blur=blur)
    finally:
        _state['soft'] = 0.0
def two_blob(outer, inner, r, bg, seed, cx=0.5, cy=0.55, rx=0.33, ry=0.30):
    rng = np.random.default_rng(seed)
    b = stim2.bg2(bg, rng)
    R = stim.R
    A = np.empty((R, R, 3)); A[:] = np.asarray(outer, float)
    m = _orig_ell(cx, cy, rx, ry)
    if r > 0:
        mi = _orig_ell(cx, cy, rx * r, ry * r, soft=0.015)
        A = A * (1 - mi[..., None]) + np.asarray(inner, float)[None, None, :] * mi[..., None]
    t = 1 + 0.025 * stim.nz(rng, 1.5) + 0.08 * stim.nz(rng, 18)
    A = np.clip(A * t[..., None], 0, 255)
    return stim.compose(b, [(A, m)], rng)
'''
open('/work/stim3.py', 'w').write(code)
import stim3
meta3 = {}
def save(name, imgs, labels):
    X = np.stack([stim.to_x(im) for im in imgs]).astype(np.float64)
    assert X.shape == (len(labels), 12288) and len(labels) <= 16 and np.abs(X).max() <= 2.01, (X.shape, len(labels))
    np.save(f'/work/{name}.npy', X); meta3[name] = labels
    np.save(f'/work/{name}_img.npy', np.stack(imgs).astype(np.float32))
W = stim.WHITE; D = (55, 38, 30); CRM = (232, 215, 185); BGp = (105, 108, 120)
BIC = dict(blaze=W, blaze_w=0.22, muzzle=W, muz_w=0.5, muz_h=0.42)
SOFTB = dict(bw=1.6, hw=1.15, ruff=(240, 225, 198), ruff_v=0.7, ruff_w=1.35, ruff_h=1.05, fluff=0.12, fluff_sigma=8.0, edge_soft=0.03, patches=[(1.95, 3.5, 1.0, 0.5, D, 'any')])
def manips(view):
    m = [('base', {}),
         ('maskfull', dict(mask_w=0.98, mask_h=0.92, mask_v=0.0)),
         ('masksmall', dict(mask_w=0.42, mask_h=0.40, mask_v=0.32)),
         ('earsbig', dict(ear_h=1.5)),
         ('earssmall', dict(ear_h=0.55)),
         ('slender', dict(bw=0.9, hw=0.92)),
         ('bulkysoft', dict(SOFTB)),
         ('pawswhite', dict(paw=W)) if view == 'sit' else ('eyesgreen', dict(eye=(150, 170, 60))),
         ('bibwhite', dict(chest=W, chest_w=0.6, leg=W)),
         ('blaze', dict(BIC)),
         ('bicolor', dict(chest=W, chest_w=0.6, leg=W, **BIC)),
         ('nolegpoints', dict(leg=CRM, tail=None)) if view == 'sit' else ('earslight', dict(ear=(215, 195, 165))),
         ('bodydtan', dict(body=(160, 135, 110), head=(160, 135, 110))),
         ('bodybrown', dict(body=(125, 100, 80), head=(125, 100, 80))),
         ('bluepoint', dict(mask=BGp, ear=BGp, leg=BGp, tail=BGp, nose=(75, 78, 88))),
         ('darkeyes', dict(eye=(40, 30, 25), pupil='round'))]
    return m
for bn, view, bg, sd in [('k01', 'sit', 'indoor', 2000), ('k02', 'face', 'indoor2', 2100)]:
    imgs = []; labs = []
    for i, (nm, ov) in enumerate(manips(view)):
        P = stim2.cat('sleek', 'dark', 'cream'); P.update(ov); P.update(stim2.V[view])
        imgs.append(stim3.render(P, bg, sd + i)); labs.append(f'CATM|{nm}|{view}|{bg}')
    save(bn, imgs, labs)
# prototypes
def proto(kind):
    if kind == 'S':
        return stim2.cat('sleek', 'dark', 'tan', extra=dict(mask_w=0.98, mask_h=0.92, mask_v=0.0, ear_h=1.4, bw=0.95, hw=0.92))
    if kind == 'B':
        P = stim2.cat('sleek', 'dark', 'cream', extra=dict(SOFTB)); P.update(body=(238, 222, 190), head=(238, 222, 190), mask_w=0.62, mask_h=0.58, ear_h=0.6, paw=W, ruff=(246, 236, 214))
        return P
    if kind == 'R':
        P = stim2.cat('sleek', 'dark', 'white', extra=dict(SOFTB)); M = (95, 75, 65)
        P.update(mask=M, mask_w=0.78, mask_h=0.5, mask_v=-0.15, ear=M, ear_h=0.6, tail=M, patches=[(1.95, 3.5, 1.0, 0.5, M, 'any')], chest=W, leg=W, paw=W, ruff=W, nose=stim.PINK, **BIC)
        return P
imgs = []; labs = []; i = 0
for view, bg in [('sit', 'indoor'), ('sit', 'couchblue'), ('sit', 'gray'), ('face', 'indoor2'), ('face', 'couchred')]:
    for kind in 'SBR':
        P = proto(kind); P.update(stim2.V[view]); imgs.append(stim3.render(P, bg, 2200 + i)); labs.append(f'PROTO|{kind}|{view}|{bg}'); i += 1
imgs.append(stim2.render_bg('couchblue', 2290)); labs.append('BG|couchblue')
save('k03', imgs, labs)
# eye / ear test on faces + orange shape calibration
imgs = []; labs = []; i = 0
for kind in ('white', 'whitepatch', 'creammask'):
    for ears in ('point', 'drop'):
        for eyes in ('blue', 'dark'):
            if kind == 'white': P = dict(body=W, head=W, nose=stim.PINK, fluff=0.0, tex=0.03); ec = (225, 215, 205)
            elif kind == 'whitepatch': P = dict(body=W, head=W, eyepatch=D, nose=stim.BLACK, fluff=0.0, tex=0.03); ec = D
            else: P = dict(body=CRM, head=CRM, mask=D, mask_w=0.72, mask_h=0.66, nose=(38, 27, 21), fluff=0.0, tex=0.03); ec = D
            P.update(ears=ears, ear=ec, ear_h=1.0, ear_l=0.9)
            P.update(dict(eye=(60, 130, 235), pupil='slit') if eyes == 'blue' else dict(eye=(40, 30, 25), pupil='round'))
            P.update(stim2.V['face']); imgs.append(stim3.render(P, 'indoor2', 2300 + i)); labs.append(f'EYE|{kind}|{ears}|{eyes}|face|indoor2'); i += 1
OB = dict(body=stim.ORANGE, head=(222, 150, 70), ears='point', ear=(190, 115, 50), ear_h=0.8, eye=stim.BLACK, nose=stim.BLACK, muzzle=(238, 196, 140), muz_w=0.36, muz_h=0.3, fluff=0.0, tex=0.03)
for bg in ('indoor', 'grassT'):
    P = dict(OB); P.update(bw=0.9, hw=0.92, tail=stim.ORANGE); P.update(stim2.V['sit']); imgs.append(stim3.render(P, bg, 2350 + i)); labs.append(f'ORANGE|slender|sit|{bg}'); i += 1
    P = dict(OB); P.update(bw=1.6, hw=1.15, ruff=(232, 168, 92), ruff_w=1.45, ruff_h=1.3, ruff_v=0.45, fluff=0.12, fluff_sigma=8.0, edge_soft=0.03, ear_h=0.45); P.update(stim2.V['sit'])
    imgs.append(stim3.render(P, bg, 2350 + i)); labs.append(f'ORANGE|bulkysoft|sit|{bg}'); i += 1
save('k04', imgs, labs)
# bulldog variants
TAN = (180, 130, 85); BRI = (75, 58, 45); K = (30, 28, 28)
def bd(v):
    P = stim.breed('bulldog')
    if v == 'white': P.update(patches=[])
    elif v == 'brownpatch': pass
    elif v == 'brindlepatch': P.update(patches=[(0.5, -0.15, 0.5, 0.55, BRI, 'head')], ear=BRI)
    elif v == 'blackpatch': P.update(patches=[(0.5, -0.15, 0.5, 0.55, K, 'head'), (-0.6, 2.3, 0.7, 0.8, K, 'body')], ear=K)
    elif v == 'tanwhite': P.update(patches=[(0.5, -0.15, 0.55, 0.6, TAN, 'head'), (-0.6, 2.2, 0.8, 0.9, TAN, 'body'), (0.7, 3.0, 0.6, 0.6, TAN, 'body')], ear=TAN)
    elif v == 'fawn': P.update(body=(190, 140, 95), chest=W, chest_w=0.45, patches=[], ear=(160, 112, 72), muzzle=(205, 160, 120))
    return P
imgs = []; labs = []; i = 0
VS = ['white', 'brownpatch', 'brindlepatch', 'blackpatch', 'tanwhite', 'fawn']
for view, bg, vs in [('sit', 'grassT', VS), ('face', 'grassT', VS), ('sit', 'indoor', VS[:4])]:
    for v in vs:
        P = bd(v); P.update(stim2.V[view]); imgs.append(stim3.render(P, bg, 2400 + i)); labs.append(f'BULLDOG|{v}|{view}|{bg}'); i += 1
save('k05', imgs, labs)
# dark-fraction sweep (concentric blobs) on indoor
imgs = []; labs = []; i = 0
for onm, oc in [('cream', CRM), ('tan', (195, 172, 140))]:
    for r in (0.0, 0.25, 0.4, 0.55, 0.7, 0.85, 1.0):
        imgs.append(stim3.two_blob(oc, D, r, 'indoor', 2500 + i)); labs.append(f'RING|{onm}|r{r}|indoor'); i += 1
imgs.append(stim2.render_bg('indoor', 2590)); labs.append('BG|indoor')
imgs.append(stim2.render_bg('indoor2', 2591)); labs.append('BG|indoor2')
save('k06', imgs, labs)
json.dump(meta3, open('/work/meta3.json', 'w'))
for nm in meta3:
    I = np.load(f'/work/{nm}_img.npy'); print(nm, len(meta3[nm]), 'pix mean', np.round(I.mean((1, 2, 3))).astype(int))
I = np.load('/work/k03_img.npy')
for k in (0, 1, 2):
    print(meta3['k03'][k]); print(stim.ascii(I[k]))
