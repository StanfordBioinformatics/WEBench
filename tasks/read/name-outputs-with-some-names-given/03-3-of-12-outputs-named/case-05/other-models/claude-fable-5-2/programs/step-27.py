# WHY: (1) add an optional eye-patch marking to the renderer; (2) build w2: ears-only manipulation on a fixed white dog (none/erect/big erect/floppy/big floppy/floppy tan/floppy grey+eye patches/erect tan) over 8 contexts; (3) build c2: cat factorial colour{ruddy,grey-brown} x fur{short,long} x bib{no,yes} over 8 contexts. Inputs only; no network is run here.
import sys, json
src = open('/work/render.py').read()
old = "        for sg in (-1, 1):\n            if kind == 'cat':\n                img = comp(img, ell(ft, 0.5+sg*ex, ey, er, er*0.8), eyec)"
new = "        if sp.get('eye_patch_col') is not None:\n            for sg in (-1, 1):\n                img = comp(img, ell(ft, 0.5+sg*ex, ey, 0.06, 0.055), field(sp['eye_patch_col'], amp))\n" + old
assert src.count(old) == 1
src = src.replace(old, new)
open('/work/render.py', 'w').write(src)
sys.path.insert(0, '/work')
import numpy as np, render
S = render.SPECS
base = dict(kind='dog', fur=(246, 246, 246), fur_amp=0.05, fluff=0.10, ruff=True, tail='none', body_thick=1.15, body_len=1.0, leg_len=0.2, leg_w=0.055)
def mk(b, **kw):
    d = dict(b); d.update(kw); return d
wv = {
 'N': mk(base, ears='none'),
 'E': mk(base, ears='erect', ear_size=1.0),
 'E2': mk(base, ears='erect', ear_size=1.5),
 'F': mk(base, ears='floppy', ear_size=1.0),
 'F2': mk(base, ears='floppy', ear_size=1.3),
 'FT': mk(base, ears='floppy', ear_size=1.0, ear_col=(205, 185, 160)),
 'FG': mk(base, ears='floppy', ear_size=1.0, ear_col=(150, 135, 120), eye_patch_col=(170, 155, 140)),
 'ET': mk(base, ears='erect', ear_size=1.0, ear_col=(205, 185, 160)),
}
wctx = [('portrait', 'grass'), ('portrait', 'indoor'), ('portrait', 'snow'), ('portrait', 'sofa'), ('sit', 'grass'), ('sit', 'indoor'), ('sit', 'snow'), ('lie', 'grass')]
X = []; meta = []
for vn, sp in wv.items():
    for k, (pose, bg) in enumerate(wctx):
        X.append(render.render(sp, pose, bg, 600+k)); meta.append((vn, pose, bg, 600+k))
X = np.array(X); print('w2', X.shape)
for i in range(4): np.save(f'/work/w2_{i}.npy', X[16*i:16*i+16].reshape(16, -1))
json.dump(meta, open('/work/w2_meta.json', 'w'))
# cats factorial
cv = {}
for col in ('R', 'G'):
    for fur in ('S', 'L'):
        for bib in ('N', 'B'):
            d = dict(kind='cat', ears='erect', ear_size=1.2, inner_ear=(210, 165, 145), eye_col=(170, 168, 65), nose_col=(150, 85, 75), pattern='ticked', leg_len=0.2, leg_w=0.035)
            if col == 'R': d.update(fur=(188, 118, 62), fur_amp=0.14, pat_col=(95, 55, 28))
            else: d.update(fur=(120, 108, 96), fur_amp=0.18, pat_col=(45, 40, 36))
            if fur == 'S': d.update(fluff=0.03, ruff=False, tail='thin', body_thick=0.85)
            else: d.update(fluff=0.14, ruff=True, tail='bushy', body_thick=1.15, body_len=1.1, streak=(40, 6), leg_w=0.05, leg_len=0.16)
            if bib == 'B': d.update(white=['chest', 'muzzle', 'paws'])
            cv[f'{col}{fur}{bib}'] = d
cctx = [(p, b) for b in ('indoor', 'sofa') for p in ('portrait', 'sit', 'side', 'lie')]
X = []; meta = []
for vn, sp in cv.items():
    for k, (pose, bg) in enumerate(cctx):
        X.append(render.render(sp, pose, bg, 500+k)); meta.append((vn, pose, bg, 500+k))
X = np.array(X); print('c2', X.shape)
for i in range(4): np.save(f'/work/c2_{i}.npy', X[16*i:16*i+16].reshape(16, -1))
json.dump(meta, open('/work/c2_meta.json', 'w'))
print(render.ascii_img(render.render(wv['FG'], 'portrait', 'grass', 600)))
print(render.ascii_img(render.render(wv['E2'], 'sit', 'indoor', 605)))
