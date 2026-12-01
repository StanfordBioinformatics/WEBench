# WHY: one more batch: blur sweep on black&white and white Havanese-type cartoons (two backgrounds) to see whether the soft-coat unit 10 takes over from the sharp-loving unit 8 as rendering gets softer. No network is run here.
import numpy as np, json, sys
sys.path.insert(0, '/work')
import stim, stim2, stim3
imgs = []; labs = []; i = 0
for v, nm in [(1, 'havanese_bw'), (0, 'havanese_white')]:
    for bg in ('grassT', 'indoor'):
        for b in (1.0, 3.0, 5.0, 8.0):
            P = stim.breed('havanese', v); P.update(stim2.V['half'])
            imgs.append(stim3.render(P, bg, 7000 + i, blur=b)); labs.append(f'HAVBLUR|{nm}|half|{bg}|blur{b}'); i += 1
X = np.stack([stim.to_x(im) for im in imgs]).astype(np.float64)
assert X.shape == (16, 12288) and np.abs(X).max() <= 2.01
np.save('/work/w01.npy', X); json.dump({'w01': labs}, open('/work/meta9.json', 'w'))
print(labs)
