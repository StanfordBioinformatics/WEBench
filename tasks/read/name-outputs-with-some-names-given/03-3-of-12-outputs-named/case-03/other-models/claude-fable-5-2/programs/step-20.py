# WHY: (1) weights-only check of the best 4x3 grouping of units by fc2 similarity; (2) build cat geometry batches (slender vs bulky-soft, calibrated on Pomeranian/Shiba) and a third batch of calibration/dog checks. No network is run here.
import numpy as np, json, sys, itertools
sys.path.insert(0, '/work')
import stim, stim2, stim3
np.set_printoptions(precision=2, suppress=True, linewidth=250)
F = np.asarray(W['fc2_w'], float); M = F @ np.asarray(W['fc1_w'], float)
def ccos(A):
    A = A - A.mean(0, keepdims=True); n = np.linalg.norm(A, axis=1); return A @ A.T / np.outer(n, n)
for name, C in [('fc2', ccos(F)), ('fc2@fc1', ccos(M))]:
    units = list(range(12)); best = []
    def parts(rem):
        if not rem: yield []; return
        a = rem[0]
        for b, c in itertools.combinations(rem[1:], 2):
            rest = [x for x in rem[1:] if x not in (b, c)]
            for p in parts(rest): yield [(a, b, c)] + p
    res = []
    for p in parts(units):
        g = {u: i for i, t in enumerate(p) for u in t}
        if g[4] != g[5] or g[2] == g[4]: continue
        s = sum(C[a, b] + C[a, c] + C[b, c] for a, b, c in p)
        res.append((s, p))
    res.sort(key=lambda t: -t[0])
    print(name, 'n partitions', len(res))
    for s, p in res[:6]: print('  %.3f' % s, p)

meta4 = {}
def save(name, imgs, labels):
    X = np.stack([stim.to_x(im) for im in imgs]).astype(np.float64)
    assert X.shape == (len(labels), 12288) and len(labels) <= 16 and np.abs(X).max() <= 2.01, (X.shape, len(labels))
    np.save(f'/work/{name}.npy', X); meta4[name] = labels
    np.save(f'/work/{name}_img.npy', np.stack(imgs).astype(np.float32))
Wh = stim.WHITE; D = (55, 38, 30)
bodies = {'tan': (195, 172, 140), 'cream': (232, 215, 185)}
ruffs = {'tan': (215, 195, 165), 'cream': (240, 225, 198)}
def catgeom(body, geom):
    P = stim2.cat('sleek', 'dark', body, extra=dict(mask_w=0.8, mask_h=0.72))
    if geom == 'slender':
        P.update(bw=0.9, hw=0.92, ear_h=1.3)
    else:
        P.update(bw=1.6, hw=1.15, ear_h=0.7, ruff=ruffs[body], ruff_v=0.7, ruff_w=1.35, ruff_h=1.05, fluff=0.12, fluff_sigma=8.0, edge_soft=0.03,
                 patches=[(1.95, 3.5, 1.0, 0.5, D, 'any')])
    return P
conds = [('sit', 'indoor'), ('sit', 'gray'), ('sit', 'indoor2'), ('half', 'indoor'), ('half', 'gray'), ('face', 'indoor2'), ('face', 'gray'), ('face', 'indoor')]
for bn, body, sd in [('m01', 'tan', 3000), ('m02', 'cream', 3100)]:
    imgs = []; labs = []; i = 0
    for view, bg in conds:
        for geom in ('slender', 'bulkysoft'):
            P = catgeom(body, geom); P.update(stim2.V[view]); imgs.append(stim3.render(P, bg, sd + i)); labs.append(f'CATG|{body}|{geom}|{view}|{bg}'); i += 1
    save(bn, imgs, labs)
# third batch: orange calibration in other views, bulldog with fine detail, havanese typical
imgs = []; labs = []; i = 0
OB = dict(body=stim.ORANGE, head=(222, 150, 70), ears='point', ear=(190, 115, 50), ear_h=0.8, eye=stim.BLACK, nose=stim.BLACK, muzzle=(238, 196, 140), muz_w=0.36, muz_h=0.3, fluff=0.0, tex=0.03)
for view, bg in [('face', 'indoor2'), ('half', 'gray')]:
    P = dict(OB); P.update(bw=0.9, hw=0.92, tail=stim.ORANGE); P.update(stim2.V[view]); imgs.append(stim3.render(P, bg, 3200 + i)); labs.append(f'ORANGE|slender|{view}|{bg}'); i += 1
    P = dict(OB); P.update(bw=1.6, hw=1.15, ruff=(232, 168, 92), ruff_w=1.45, ruff_h=1.3, ruff_v=0.45, fluff=0.12, fluff_sigma=8.0, edge_soft=0.03, ear_h=0.45); P.update(stim2.V[view])
    imgs.append(stim3.render(P, bg, 3200 + i)); labs.append(f'ORANGE|bulkysoft|{view}|{bg}'); i += 1
BRI = (75, 58, 45)
for view in ('sit', 'half'):
    for v in ('white', 'brindle'):
        P = stim.breed('bulldog'); P.update(patches=[] if v == 'white' else [(0.5, -0.15, 0.5, 0.55, BRI, 'head')], tex=0.08, tex_sigma=2.5)
        if v == 'brindle': P.update(ear=BRI)
        P.update(stim2.V[view]); imgs.append(stim3.render(P, 'grassT', 3220 + i)); labs.append(f'BULLDOGdetail|{v}|{view}|grassT'); i += 1
for v, bg in [(0, 'indoor'), (0, 'grassT'), (1, 'indoor'), (1, 'grassT')]:
    P = stim.breed('havanese', v); P.update(stim2.V['half']); imgs.append(stim3.render(P, bg, 3240 + i)); labs.append(f'HAVANESE|v{v}|half|{bg}'); i += 1
for bg in ('indoor', 'grassT'):
    P = stim.breed('havanese', 0); P.update(body=(34, 31, 31), ear=(28, 26, 26), eye=(70, 50, 35), nose=(12, 12, 12)); P.update(stim2.V['half'])
    imgs.append(stim3.render(P, bg, 3260 + i)); labs.append(f'HAVANESE|black|half|{bg}'); i += 1
for bg in ('indoor', 'grassT'):
    P = stim.breed('wheaten'); P.update(stim2.V['half']); imgs.append(stim3.render(P, bg, 3270 + i)); labs.append(f'WHEATEN|half|{bg}'); i += 1
save('m03', imgs, labs)
json.dump(meta4, open('/work/meta4.json', 'w'))
for nm in meta4:
    I = np.load(f'/work/{nm}_img.npy'); print(nm, len(meta4[nm]), 'pix mean', np.round(I.mean((1, 2, 3))).astype(int))
I = np.load('/work/m01_img.npy')
for k in (6, 7):
    print(meta4['m01'][k]); print(stim.ascii(I[k]))
