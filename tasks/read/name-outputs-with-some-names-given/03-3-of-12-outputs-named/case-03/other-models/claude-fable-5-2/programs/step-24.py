# WHY: build one batch testing fine-texture tolerance (animal-only texture amplitude sweep) for masked cats, calibrated on the orange Pomeranian(known unit 2)/unit 0 pair. No network is run here.
import numpy as np, json, sys
sys.path.insert(0, '/work')
import stim, stim2, stim3
D = (55, 38, 30)
bodies = {'tan': (195, 172, 140), 'cream': (232, 215, 185)}
ruffs = {'tan': (215, 195, 165), 'cream': (240, 225, 198)}
def catbulky(body):
    P = stim2.cat('sleek', 'dark', body, extra=dict(mask_w=0.8, mask_h=0.72))
    P.update(bw=1.6, hw=1.15, ear_h=0.7, ruff=ruffs[body], ruff_v=0.7, ruff_w=1.35, ruff_h=1.05, fluff=0.12, fluff_sigma=8.0, edge_soft=0.03,
             patches=[(1.95, 3.5, 1.0, 0.5, D, 'any')])
    return P
OB = dict(body=stim.ORANGE, head=(222, 150, 70), ears='point', ear=(190, 115, 50), ear_h=0.45, eye=stim.BLACK, nose=stim.BLACK, muzzle=(238, 196, 140), muz_w=0.36, muz_h=0.3,
          bw=1.6, hw=1.15, ruff=(232, 168, 92), ruff_w=1.45, ruff_h=1.3, ruff_v=0.45, fluff=0.12, fluff_sigma=8.0, edge_soft=0.03)
levels = [0.0, 0.06, 0.12, 0.2]
imgs = []; labs = []; i = 0
for nm, mk, view, bg in [('ORANGE', lambda: dict(OB), 'half', 'gray'), ('CATtan', lambda: catbulky('tan'), 'half', 'gray'),
                         ('CATcream', lambda: catbulky('cream'), 'half', 'indoor2'), ('CATtan', lambda: catbulky('tan'), 'face', 'gray')]:
    for t in levels:
        P = mk(); P.update(tex=t, tex_sigma=3.0); P.update(stim2.V[view])
        imgs.append(stim3.render(P, bg, 4000 + i)); labs.append(f'TEX|{nm}|{view}|{bg}|tex{t}'); i += 1
X = np.stack([stim.to_x(im) for im in imgs]).astype(np.float64)
assert X.shape == (16, 12288) and np.abs(X).max() <= 2.01
np.save('/work/x01.npy', X); json.dump({'x01': labs}, open('/work/meta5.json', 'w'))
I = np.stack(imgs)
print('pix mean', np.round(I.mean((1, 2, 3))).astype(int)); print('pix std', np.round(I.std((1, 2, 3))).astype(int))
print(labs[7]); print(stim.ascii(I[7]))
