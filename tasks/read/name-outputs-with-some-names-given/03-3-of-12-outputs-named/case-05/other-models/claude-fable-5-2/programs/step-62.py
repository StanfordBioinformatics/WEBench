# WHY: build a one-pass dose-response test of outline fluffiness (0.0, 0.07, 0.14, 0.22) on an earless white dog in 4 grass contexts; fluff is a cue independent of ears and dark markings (Samoyed coat stands off, Great Pyrenees coat lies flatter). Inputs only; no network is run here.
import sys, json
sys.path.insert(0, '/work')
import numpy as np, render
X = []; meta = []
ctx = [('portrait', 'grass'), ('sit', 'grass'), ('lie', 'grass'), ('side', 'grass')]
for fl in (0.0, 0.07, 0.14, 0.22):
    sp = dict(kind='dog', fur=(246, 246, 246), fur_amp=0.05, fluff=fl, ruff=True, tail='none', ears='none', body_thick=1.15, body_len=1.0, leg_len=0.2, leg_w=0.055)
    for k, (pose, bg) in enumerate(ctx):
        X.append(render.render(sp, pose, bg, 1400+k)); meta.append((f'fluff_{fl}', pose, bg, 1400+k))
np.save('/work/fl_0.npy', np.array(X).reshape(16, -1)); json.dump(meta, open('/work/fl_meta.json', 'w'))
print(len(meta))
