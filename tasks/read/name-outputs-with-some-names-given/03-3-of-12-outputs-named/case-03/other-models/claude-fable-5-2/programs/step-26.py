# WHY: build one batch testing global blur (soft-focus) tolerance for masked cats, calibrated on the orange Pomeranian(known unit 2)/unit 0 pair. No network is run here.
import numpy as np, json, sys
sys.path.insert(0, '/work')
import stim, stim2, stim3
D = (55, 38, 30)
bodies = {'tan': (195, 172, 140), 'cream': (232, 215, 185)}
ruffs = {'tan': (215, 195, 165), 'cream': (240, 225, 198)}
def catmid(body):
    # medium geometry (neither slender nor bulky), crisp edges, so that only blur varies
    return stim2.cat('sleek', 'dark', body, extra=dict(mask_w=0.8, mask_h=0.72, bw=1.3, hw=1.05, ear_h=0.9))
OB = dict(body=stim.ORANGE, head=(222, 150, 70), ears='point', ear=(190, 115, 50), ear_h=0.7, eye=stim.BLACK, nose=stim.BLACK, muzzle=(238, 196, 140), muz_w=0.36, muz_h=0.3,
          bw=1.3, hw=1.05, fluff=0.0, tex=0.03, chest=(244, 234, 214), chest_w=0.45)
levels = [1.0, 3.0, 5.0, 8.0]
imgs = []; labs = []; i = 0
for nm, mk, view, bg in [('ORANGE', lambda: dict(OB), 'half', 'gray'), ('CATtan', lambda: catmid('tan'), 'half', 'gray'),
                         ('CATcream', lambda: catmid('cream'), 'half', 'indoor2'), ('CATtan', lambda: catmid('tan'), 'face', 'gray')]:
    for b in levels:
        P = mk(); P.update(stim2.V[view])
        imgs.append(stim3.render(P, bg, 4100 + i, blur=b)); labs.append(f'BLUR|{nm}|{view}|{bg}|blur{b}'); i += 1
X = np.stack([stim.to_x(im) for im in imgs]).astype(np.float64)
assert X.shape == (16, 12288) and np.abs(X).max() <= 2.01
np.save('/work/x02.npy', X); json.dump({'x02': labs}, open('/work/meta6.json', 'w'))
I = np.stack(imgs)
print('pix mean', np.round(I.mean((1, 2, 3))).astype(int)); print('pix std', np.round(I.std((1, 2, 3))).astype(int))
