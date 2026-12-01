# WHY: build two batches: (y01) Ragdoll-vs-Birman marking patterns rendered with soft focus where units 1/3 are active; (y02) blur sweeps on white/black dog stimuli to read coat-type (sharp vs soft) preference of units 8/9/10. No network is run here.
import numpy as np, json, sys
sys.path.insert(0, '/work')
import stim, stim2, stim3
Wh = stim.WHITE; D = (55, 38, 30); BGp = (105, 108, 120); CRM = (232, 215, 185)
def catmid(body='cream'):
    return stim2.cat('sleek', 'dark', body, extra=dict(mask_w=0.8, mask_h=0.72, bw=1.4, hw=1.08, ear_h=0.8))
def pattern(p, body='cream'):
    P = catmid(body)
    if p == 'seal':
        pass
    elif p == 'bicolor':
        P.update(mask_v=-0.2, mask_w=0.85, mask_h=0.55, muzzle=Wh, muz_v=0.5, muz_w=0.62, muz_h=0.55, blaze=Wh, blaze_w=0.3, chest=Wh, chest_w=0.8, leg=Wh, nose=stim.PINK)
    elif p == 'blue':
        P.update(mask=BGp, ear=BGp, leg=BGp, tail=BGp, nose=(75, 78, 88))
    elif p == 'mitted':
        P.update(patches=[(0.0, 0.78, 0.32, 0.2, Wh, 'head')], chest=Wh, chest_w=0.5, paw=Wh)
    elif p == 'gloves':
        P.update(paw=Wh)
    return P
meta7 = {}
def save(name, imgs, labels):
    X = np.stack([stim.to_x(im) for im in imgs]).astype(np.float64)
    assert X.shape == (len(labels), 12288) and len(labels) <= 16 and np.abs(X).max() <= 2.01, (X.shape, len(labels))
    np.save(f'/work/{name}.npy', X); meta7[name] = labels
imgs = []; labs = []; i = 0
for view, bg in [('half', 'indoor2'), ('half', 'gray'), ('face', 'gray')]:
    for p in ('seal', 'bicolor', 'blue', 'mitted'):
        P = pattern(p); P.update(stim2.V[view]); imgs.append(stim3.render(P, bg, 5000 + i, blur=5.0)); labs.append(f'RB|{p}|{view}|{bg}|blur5'); i += 1
for p in ('seal', 'gloves', 'bicolor'):
    P = pattern(p); P.update(stim2.V['sit']); imgs.append(stim3.render(P, 'indoor2', 5000 + i, blur=5.0)); labs.append(f'RB|{p}|sit|indoor2|blur5'); i += 1
P = pattern('seal', 'white'); P.update(stim2.V['half']); imgs.append(stim3.render(P, 'indoor2', 5000 + i, blur=5.0)); labs.append('RB|seal_whitebody|half|indoor2|blur5')
save('y01', imgs, labs)
imgs = []; labs = []; i = 0
for nm, pt, bg in [('white_blackpatch', 'white_blackpatch', 'indoor'), ('black', 'black', 'indoor'), ('white_blackspeck', 'white_blackspeck', 'grassT'), ('white', 'white', 'grassT')]:
    for b in (1.0, 3.0, 5.0, 8.0):
        P = stim2.dogG1(pt, 'smooth'); P.update(stim2.V['half']); imgs.append(stim3.render(P, bg, 5100 + i, blur=b)); labs.append(f'DOGBLUR|{nm}|half|{bg}|blur{b}'); i += 1
save('y02', imgs, labs)
json.dump(meta7, open('/work/meta7.json', 'w'))
print({k: len(v) for k, v in meta7.items()})
