# WHY: calibration of the ear cue on a pair with a known anchor: black dog with no ears / erect ears / big erect ears / floppy ears in 4 contexts; check whether erect ears favour unit 11 (Scottish Terrier, named) over unit 4. Inputs only; no network is run here.
import sys, json
sys.path.insert(0, '/work')
import numpy as np, render
base = dict(kind='dog', fur=render.BLACK, fur_amp=0.45, fluff=0.08, ruff=True, tail='none', body_thick=1.15, body_len=1.0, leg_len=0.2, leg_w=0.055, streak=(40, 8))
V = {'N': dict(base, ears='none'), 'E': dict(base, ears='erect', ear_size=1.0), 'E2': dict(base, ears='erect', ear_size=1.4), 'F': dict(base, ears='floppy', ear_size=1.0)}
ctx = [('portrait', 'grass'), ('portrait', 'indoor'), ('sit', 'grass'), ('sit', 'indoor')]
X = []; meta = []
for vn, sp in V.items():
    for k, (pose, bg) in enumerate(ctx):
        X.append(render.render(sp, pose, bg, 1500+k)); meta.append((vn, pose, bg, 1500+k))
np.save('/work/bk_0.npy', np.array(X).reshape(16, -1)); json.dump(meta, open('/work/bk_meta.json', 'w'))
print(len(meta))
