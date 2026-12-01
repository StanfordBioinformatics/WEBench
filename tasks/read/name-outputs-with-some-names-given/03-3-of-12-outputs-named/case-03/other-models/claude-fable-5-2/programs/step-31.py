# WHY: final sanity round: breed prototypes rendered with coat-appropriate sharpness (short coats sharp, soft long coats blurred), two backgrounds, to check that each prototype's top unit agrees with the inferred assignment (named units 2/4/5 act as calibration). No network is run here.
import numpy as np, json, sys
sys.path.insert(0, '/work')
import stim, stim2, stim3
Wh = stim.WHITE; D = (55, 38, 30)
def catmid(body='cream'):
    return stim2.cat('sleek', 'dark', body, extra=dict(mask_w=0.8, mask_h=0.72, bw=1.4, hw=1.08, ear_h=0.8))
def protos():
    L = []
    P = stim.breed('bulldog'); P.update(tex=0.05, tex_sigma=2.5); L.append(('bulldog', P, 1.0, 'dog'))
    P = stim.breed('apbt', 0); P.update(tex=0.06, tex_sigma=2.5); L.append(('apbt_red', P, 1.0, 'dog'))
    P = stim.breed('apbt', 1); P.update(tex=0.06, tex_sigma=2.5); L.append(('apbt_blue', P, 1.0, 'dog'))
    P = stim.breed('beagle'); P.update(tex=0.05, tex_sigma=2.5); L.append(('beagle', P, 1.0, 'dog'))
    P = stim.breed('shiba'); P.update(tex=0.05, tex_sigma=2.5, bw=1.0); L.append(('shiba', P, 1.0, 'dog'))
    P = stim2.cat('sleek', 'dark', 'tan', extra=dict(mask_w=0.85, mask_h=0.78, bw=1.1, hw=1.0, ear_h=1.2)); L.append(('siamese', P, 1.5, 'cat'))
    P = stim.breed('pomeranian'); P.update(fluff=0.12, fluff_sigma=8.0, edge_soft=0.03, tex=0.03, bw=1.6); L.append(('pomeranian', P, 4.0, 'dog'))
    P = catmid('cream'); P.update(paw=Wh, bw=1.5, ruff=(240, 225, 198), ruff_v=0.7, ruff_w=1.35, ruff_h=1.05); L.append(('birman', P, 5.0, 'cat'))
    P = catmid('cream'); P.update(mask_v=-0.2, mask_w=0.85, mask_h=0.55, muzzle=Wh, muz_v=0.5, muz_w=0.62, muz_h=0.55, blaze=Wh, blaze_w=0.3, chest=Wh, chest_w=0.8, leg=Wh, nose=stim.PINK, bw=1.5)
    L.append(('ragdoll', P, 5.0, 'cat'))
    P = stim.breed('havanese', 0); P.update(body=(34, 31, 31), ear=(28, 26, 26), eye=(70, 50, 35), nose=(12, 12, 12)); L.append(('havanese_black', P, 3.0, 'dog'))
    P = stim.breed('havanese', 0); L.append(('havanese_white', P, 3.0, 'dog'))
    P = stim.breed('havanese', 1); L.append(('havanese_bw', P, 3.0, 'dog'))
    P = stim.breed('wheaten'); L.append(('wheaten', P, 2.0, 'dog'))
    P = stim.breed('setter'); L.append(('setter', P, 1.0, 'dog'))
    P = stim.breed('stbernard'); L.append(('stbernard', P, 1.5, 'dog'))
    P = stim.breed('shiba'); P.update(bw=1.0); L.append(('shiba_soft', P, 4.0, 'dog'))
    return L
meta8 = {}
for bn, dogbg, catbg, sd in [('z01', 'grassT', 'indoor2', 6000), ('z02', 'indoor', 'gray', 6100)]:
    imgs = []; labs = []
    for i, (nm, P, blur, kind) in enumerate(protos()):
        bg = dogbg if kind == 'dog' else catbg
        P = dict(P); P.update(stim2.V['half'])
        imgs.append(stim3.render(P, bg, sd + i, blur=blur)); labs.append(f'PROTO2|{nm}|half|{bg}|blur{blur}')
    X = np.stack([stim.to_x(im) for im in imgs]).astype(np.float64)
    assert X.shape == (16, 12288) and np.abs(X).max() <= 2.01
    np.save(f'/work/{bn}.npy', X); meta8[bn] = labs
json.dump(meta8, open('/work/meta8.json', 'w'))
print(meta8['z01'])
