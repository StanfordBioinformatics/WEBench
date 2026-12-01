# WHY: build survey-1 probe files: for each of the 12 breed designs, 8 renders (4 poses x {grass, indoor}) using seeds shared across breeds (paired design), saved as 6 files of 16 inputs for EXECUTE.
import sys, json
sys.path.insert(0, '/work')
import numpy as np, render
poses = ['portrait', 'sit', 'side', 'lie']
bgs = ['grass', 'indoor']
meta = []
X = []
for b in render.BREEDS:
    for k in range(8):
        pose = poses[k % 4]; bg = bgs[k // 4]; seed = 100 + k
        X.append(render.render(render.SPECS[b], pose, bg, seed))
        meta.append((b, pose, bg, seed))
X = np.array(X)
print(X.shape, X.min(), X.max())
for i in range(6):
    np.save(f'/work/s1_{i}.npy', X[16*i:16*(i+1)].reshape(16, -1))
json.dump(meta, open('/work/s1_meta.json', 'w'))
# quick sanity: mean RGB per breed
for bi, b in enumerate(render.BREEDS):
    im = X[8*bi:8*bi+8].transpose(0, 2, 3, 1)*0.25+0.5
    print(b, (im.mean((0, 1, 2))*255).round())
