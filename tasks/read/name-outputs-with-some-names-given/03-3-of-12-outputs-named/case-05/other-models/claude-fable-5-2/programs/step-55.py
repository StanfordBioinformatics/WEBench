# WHY: build two last single-pass probe sets: (w5) replication of the badger-mask effect in new portrait contexts (plain floppy / badger floppy / plain erect / biscuit-eared erect x grass, indoor, sofa, snow); (c3) coat-colour sweep on a short-haired ticked cat (greys to browns to ruddy) in 2 contexts, to see over which colours unit 6 vs unit 0 dominates. Inputs only; no network is run here.
import sys, json
sys.path.insert(0, '/work')
import numpy as np, render
base = dict(kind='dog', fur=(246, 246, 246), fur_amp=0.05, fluff=0.08, ruff=True, tail='none', body_thick=1.15, body_len=1.0, leg_len=0.2, leg_w=0.055)
DG = (70, 62, 55); BI = (215, 190, 150)
V = {
 'floppy_plain': dict(base, ears='floppy'),
 'floppy_badger': dict(base, ears='floppy', ear_col=DG, eye_patch_col=DG),
 'erect_plain': dict(base, ears='erect', ear_size=0.8),
 'erect_biscuit': dict(base, ears='erect', ear_size=0.8, ear_col=BI),
}
ctx = [('portrait', 'grass'), ('portrait', 'indoor'), ('portrait', 'sofa'), ('portrait', 'snow')]
X = []; meta = []
for vn, sp in V.items():
    for k, (pose, bg) in enumerate(ctx):
        X.append(render.render(sp, pose, bg, 1100+k)); meta.append((vn, pose, bg, 1100+k))
np.save('/work/w5_0.npy', np.array(X).reshape(16, -1)); json.dump(meta, open('/work/w5_meta.json', 'w'))
cols = [('grey', (120, 115, 110)), ('grey_brown', (125, 108, 92)), ('brown', (135, 105, 80)), ('warm_brown', (150, 105, 68)),
        ('ruddy_dark', (160, 100, 55)), ('ruddy', (188, 118, 62)), ('sepia', (105, 75, 50)), ('blue_grey', (130, 135, 145))]
X = []; meta = []
for cn, c in cols:
    sp = dict(kind='cat', fur=c, fur_amp=0.14, pattern='ticked', pat_col=tuple(int(v*0.5) for v in c), fluff=0.03, ears='erect', ear_size=1.3,
              inner_ear=(215, 160, 130), eye_col=(170, 165, 60), tail='thin', body_thick=0.8, leg_len=0.22, leg_w=0.03, nose_col=(150, 80, 70))
    for k, (pose, bg) in enumerate([('sit', 'indoor'), ('lie', 'sofa')]):
        X.append(render.render(sp, pose, bg, 1200+k)); meta.append((cn, pose, bg, 1200+k))
np.save('/work/c3_0.npy', np.array(X).reshape(16, -1)); json.dump(meta, open('/work/c3_meta.json', 'w'))
print('saved', len(meta))
