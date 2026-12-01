# WHY: build one last pass of 16 background-only images (grass x3, snow x3, indoor x3, sofa x3, pavement x2, water x2) to read each unit's context preference as an independent sanity check (e.g. water/outdoor for Newfoundland, snow vs grass for the two white units). Inputs only; no network is run here.
import sys, json
sys.path.insert(0, '/work')
import numpy as np, render
plan = [('grass', 3), ('snow', 3), ('indoor', 3), ('sofa', 3), ('pavement', 2), ('water', 2)]
X = []; meta = []
seed = 1300
for bg, n in plan:
    for i in range(n):
        X.append(render.render({}, 'portrait', bg, seed, animal=False)); meta.append((bg, seed)); seed += 1
np.save('/work/bg_0.npy', np.array(X).reshape(16, -1)); json.dump(meta, open('/work/bg_meta.json', 'w'))
print(len(meta), meta)
