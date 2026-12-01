# WHY: build w3: (A) side-view white dog, tail {curl, down} x ears {erect, floppy} over 4 contexts; (B) all-white versions of six dog shapes (Pomeranian, Shiba, Newfoundland, Wheaten, Scottie, Pug) over 5 contexts, plus 2 background-only controls. Tests whether spitz-like shapes favour unit 3 and mountain/drop-eared shapes favour unit 2. Inputs only; no network is run here.
import sys, json
sys.path.insert(0, '/work')
import numpy as np, render
S = render.SPECS
X = []; meta = []
base = dict(kind='dog', fur=(246, 246, 246), fur_amp=0.05, fluff=0.10, ruff=True, body_thick=1.15, body_len=1.0, leg_len=0.2, leg_w=0.055)
actx = [('side', 'grass', 800), ('side', 'grass', 801), ('side', 'snow', 802), ('side', 'indoor', 803)]
for tail in ('curl', 'down'):
    for ears in ('erect', 'floppy'):
        sp = dict(base); sp.update(tail=tail, ears=ears, ear_size=0.8 if ears == 'erect' else 1.0)
        for (pose, bg, seed) in actx:
            X.append(render.render(sp, pose, bg, seed, s=1.15)); meta.append((f'A_{tail}_{ears}', pose, bg, seed))
def whiten(name):
    d = dict(S[name]); d.update(fur=(246, 246, 246), fur_amp=0.05)
    for k in ('white', 'tan', 'pattern', 'muzzle_col', 'ear_col', 'beard_col'):
        d.pop(k, None)
    return d
bctx = [('portrait', 'grass', 810), ('portrait', 'indoor', 811), ('sit', 'grass', 812), ('sit', 'snow', 813), ('side', 'grass', 814)]
for name in ('pomeranian', 'shiba', 'newfoundland', 'wheaten', 'scottie', 'pug'):
    sp = whiten(name)
    for (pose, bg, seed) in bctx:
        X.append(render.render(sp, pose, bg, seed)); meta.append((f'B_{name}_white', pose, bg, seed))
for (pose, bg, seed) in bctx[:2]:
    X.append(render.render(base, pose, bg, seed, animal=False)); meta.append(('BG_only', pose, bg, seed))
X = np.array(X); print(X.shape)
for i in range(3): np.save(f'/work/w3_{i}.npy', X[16*i:16*i+16].reshape(16, -1))
json.dump(meta, open('/work/w3_meta.json', 'w'))
print(render.ascii_img(render.render(dict(base, tail='curl', ears='erect', ear_size=0.8), 'side', 'grass', 800, s=1.15)))
