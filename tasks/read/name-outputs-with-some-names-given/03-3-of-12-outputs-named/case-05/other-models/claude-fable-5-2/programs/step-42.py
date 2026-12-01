# WHY: build (sp) species test: identical orange coat, kind {cat, dog} x white markings {none, cheeks/chest/belly} over 8 contexts - checks that units 0, 6, 9 are cat units and 1, 7, 10 dog units; (s2) replicate survey of the 12 breed designs in new contexts (sofa, snow, pavement) with new seeds to check robustness of the whole reading including the 3 named anchors. Inputs only; no network is run here.
import sys, json
sys.path.insert(0, '/work')
import numpy as np, render
S = render.SPECS
X = []; meta = []
ctx = [(p, b) for b in ('indoor', 'grass') for p in ('portrait', 'sit', 'side', 'lie')]
for kind in ('cat', 'dog'):
    for wm in ('none', 'white'):
        sp = dict(kind=kind, fur=(200, 128, 67), fur_amp=0.12, fluff=0.04, ears='erect', ear_size=1.0, body_thick=0.9, leg_len=0.21, leg_w=0.04)
        if kind == 'cat': sp.update(tail='thin', inner_ear=(215, 165, 140), eye_col=(170, 165, 60), nose_col=(150, 85, 75))
        else: sp.update(tail='curl')
        if wm == 'white': sp.update(white=['cheeks', 'chest', 'belly'])
        for k, (pose, bg) in enumerate(ctx):
            X.append(render.render(sp, pose, bg, 950+k)); meta.append((f'{kind}_{wm}', pose, bg, 950+k))
X = np.array(X); print('sp', X.shape)
for i in range(2): np.save(f'/work/sp_{i}.npy', X[16*i:16*i+16].reshape(16, -1))
json.dump(meta, open('/work/sp_meta.json', 'w'))
# replicate survey
ctx2 = [('portrait', 'sofa'), ('sit', 'sofa'), ('side', 'sofa'), ('lie', 'sofa'), ('portrait', 'snow'), ('side', 'snow'), ('sit', 'pavement'), ('lie', 'pavement')]
X = []; meta = []
for b in render.BREEDS:
    for k, (pose, bg) in enumerate(ctx2):
        X.append(render.render(S[b], pose, bg, 900+k)); meta.append((b, pose, bg, 900+k))
X = np.array(X); print('s2', X.shape)
for i in range(6): np.save(f'/work/s2_{i}.npy', X[16*i:16*i+16].reshape(16, -1))
json.dump(meta, open('/work/s2_meta.json', 'w'))
