# WHY: Render 8 probes per breed (varied poses/seeds/bg) — the average response profile
# per breed is the score basis. Save batch of 96 inputs (multiple EXECUTE passes).
import sys, json, numpy as np
sys.path.insert(0,'/work')
import render as rd
SPECS = json.load(open('/work/specs.json'))
names = list(SPECS.keys())
Xs = []
for j,name in enumerate(names):
    spec = dict(SPECS[name])
    spec['patterns'] = [tuple(p) for p in spec['patterns']]
    for k in range(8):
        pose = 'head' if k%2==0 else 'body'
        rng = np.random.default_rng(3000+100*j+k)
        im = rd.render(spec, pose, rng)
        Xs.append(((im/255.0-0.5)/0.25).transpose(2,0,1).ravel())
X = np.array(Xs)
np.save('/work/in_batch1.npy', X)
print("batch saved", X.shape)
