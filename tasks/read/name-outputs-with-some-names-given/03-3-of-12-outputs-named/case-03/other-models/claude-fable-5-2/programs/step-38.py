# WHY: one more confirmation batch for unit 8 = American Bulldog: sharp (blur 1) pure-white smooth short-coat dogs across views/backgrounds (among these breeds only the Bulldog is a smooth, mostly white dog), plus a few sharp comparison dogs. No network is run here.
import numpy as np, json, sys
sys.path.insert(0, '/work')
import stim, stim2, stim3
imgs = []; labs = []; i = 0
for view in ('sit', 'half', 'face'):
    for bg in ('grassT', 'indoor', 'pave'):
        P = stim2.dogG1('white', 'smooth'); P.update(stim2.V[view])
        imgs.append(stim3.render(P, bg, 8000 + i, blur=1.0)); labs.append(f'WHITEDOG|plain|{view}|{bg}|blur1'); i += 1
for bg in ('grassT', 'indoor'):
    P = stim.breed('bulldog'); P.update(patches=[]); P.update(stim2.V['half'])
    imgs.append(stim3.render(P, bg, 8000 + i, blur=1.0)); labs.append(f'WHITEDOG|bulldogpreset_nopatch|half|{bg}|blur1'); i += 1
for bg in ('grassT', 'indoor'):
    P = stim2.dogG1('white', 'smooth'); P.update(patches=[(0.5, -0.15, 0.4, 0.42, (30, 28, 28), 'head')]); P.update(stim2.V['half'])
    imgs.append(stim3.render(P, bg, 8000 + i, blur=1.0)); labs.append(f'WHITEDOG|small_black_eyepatch|half|{bg}|blur1'); i += 1
for nm, P in [('havanese_white', stim.breed('havanese', 0)), ('setter', stim.breed('setter')), ('beagle', stim.breed('beagle'))]:
    P = dict(P); P.update(stim2.V['half'])
    imgs.append(stim3.render(P, 'pave', 8000 + i, blur=1.0)); labs.append(f'CMP|{nm}|half|pave|blur1'); i += 1
X = np.stack([stim.to_x(im) for im in imgs]).astype(np.float64)
assert X.shape == (16, 12288) and np.abs(X).max() <= 2.01
np.save('/work/v01.npy', X); json.dump({'v01': labs}, open('/work/meta10.json', 'w'))
print(labs)
