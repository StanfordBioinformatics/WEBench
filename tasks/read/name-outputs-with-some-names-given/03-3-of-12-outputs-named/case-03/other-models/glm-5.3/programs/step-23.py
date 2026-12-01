# WHY: Render 12 head-pose calibration probes and save for EXECUTE.
import sys, json, numpy as np
sys.path.insert(0,'/work')
import render as rd
SPECS = json.load(open('/work/specs.json'))
names = list(SPECS.keys())
X = []
for j,name in enumerate(names):
    spec = dict(SPECS[name])
    spec['patterns'] = [tuple(p) for p in spec['patterns']]
    im = rd.render(spec, 'head', np.random.default_rng(200+j))
    X.append(((im/255.0-0.5)/0.25).transpose(2,0,1).ravel())
X = np.array(X)
np.save('/work/in_cal_head.npy', X)
json.dump(names, open('/work/cal_names.json','w'))
for j,name in enumerate(names):
    im = X[j].reshape(3,64,64)
    print(f"{j:2d} {name:12s} meanRGB={im.reshape(3,-1).mean(1).round(2)} center={im[:,28:36,28:36].reshape(3,-1).mean(1).round(1)}")
