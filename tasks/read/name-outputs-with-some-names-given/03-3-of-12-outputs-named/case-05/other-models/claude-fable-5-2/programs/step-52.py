# WHY: build w4: white drop-eared dog with marking variants (plain; dark-grey ears; dark eye patches; both = badger mask; black muzzle; smile+tongue; tan ears+patches; plain erect ears for reference) over 4 portrait/sit contexts. Dark head markings occur in Great Pyrenees but never in Samoyeds, so the direction of the shift in z3 - z2 discriminates the two readings. Inputs only; no network is run here.
import sys, json
sys.path.insert(0, '/work')
import numpy as np, render
base = dict(kind='dog', fur=(246, 246, 246), fur_amp=0.05, fluff=0.08, ruff=True, tail='none', body_thick=1.15, body_len=1.0, leg_len=0.2, leg_w=0.055, ears='floppy', ear_size=1.0)
DG = (70, 62, 55); TN = (175, 140, 100)
def mk(**kw):
    d = dict(base); d.update(kw); return d
V = {
 'V0_plain': mk(),
 'V1_dark_ears': mk(ear_col=DG),
 'V2_dark_eyepatch': mk(eye_patch_col=DG),
 'V3_badger_mask': mk(ear_col=DG, eye_patch_col=DG),
 'V4_black_muzzle': mk(muzzle_col=(40, 34, 32)),
 'V5_smile_tongue': mk(smile=True, tongue=True),
 'V6_tan_marks': mk(ear_col=TN, eye_patch_col=TN),
 'V7_erect_plain': mk(ears='erect', ear_size=0.8),
}
ctx = [('portrait', 'grass'), ('portrait', 'indoor'), ('sit', 'grass'), ('sit', 'indoor')]
X = []; meta = []
for vn, sp in V.items():
    for k, (pose, bg) in enumerate(ctx):
        X.append(render.render(sp, pose, bg, 1000+k)); meta.append((vn, pose, bg, 1000+k))
X = np.array(X); print(X.shape)
for i in range(2): np.save(f'/work/w4_{i}.npy', X[16*i:16*i+16].reshape(16, -1))
json.dump(meta, open('/work/w4_meta.json', 'w'))
print(render.ascii_img(render.render(V['V3_badger_mask'], 'portrait', 'grass', 1000)))
