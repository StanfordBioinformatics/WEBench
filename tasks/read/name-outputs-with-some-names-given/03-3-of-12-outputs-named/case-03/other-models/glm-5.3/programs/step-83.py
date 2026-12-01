# WHY: Render 16 final probes: 4 Birman (light mask, gloves, fluffy), 4 Siamese (very dark
# full mask, short coat), 4 Wheaten (solid pale wheat, beard), 4 Setter (white, dense orange belton).
import sys, json, numpy as np
sys.path.insert(0,'/work')
import render5 as rd, render6 as rd6

probes = []; labels = []
def add(name, im):
    probes.append(((im/255.0-0.5)/0.25).transpose(2,0,1).ravel()); labels.append(name)

# Birman: cream body, LIGHT-medium points, gloves, fluffy round head
for k in range(4):
    sp = dict(head_size=1.05, fluff=0.5, mask_h=0.70, mask_w=0.78, mask_off=0.08,
        base=[240,231,212], point=[95,78,64], gloves=True, nose=[190,150,145],
        iris=[100,150,205], paw_points=True)
    add(f'birman{k}', rd6.colorpoint_cat(sp, np.random.default_rng(12100+k), 'portrait' if k%2==0 else 'sit'))

# Siamese: ivory body, VERY dark full mask covering face, short coat, big ears
for k in range(4):
    sp = dict(head_size=0.88, fluff=0.06, mask_h=1.0, mask_w=1.0, mask_off=0.0,
        base=[236,225,204], point=[38,32,28], gloves=False, nose=[45,38,34],
        iris=[100,150,205], paw_points=True)
    add(f'siamese{k}', rd6.colorpoint_cat(sp, np.random.default_rng(12200+k), 'portrait' if k%2==0 else 'sit'))

# Wheaten: solid pale wheat color, beard, drop ears
for k in range(4):
    sp = dict(head_size=1.0, fluff=0.5, ear='drop', ear_len=0.95, size=0.78, tail='drop',
        base=[224,201,152], nose=[35,30,27], muzzle_len=1.0, muzzle_w=0.95, head_scale=1.0,
        patterns=[['beard',[238,218,172]]])
    add(f'wheaten{k}', rd.render(sp, 'portrait' if k%2==0 else 'stand_dog', np.random.default_rng(12300+k)))

# Setter: white base + dense orange belton speckles, feathered long ears
for k in range(4):
    sp = dict(head_size=1.0, fluff=0.6, ear='drop', ear_len=1.5, size=0.88, tail='drop',
        base=[251,249,246], nose=[30,26,23], muzzle_len=1.25, muzzle_w=0.82, head_scale=1.0,
        patterns=[['ticking',[212,130,68]],['cheeks',[218,144,80]]])
    sp['tick_thr']=0.2+0.15*k
    add(f'setter{k}', rd.render(sp, 'portrait' if k%2==0 else 'stand_dog', np.random.default_rng(12400+k)))

np.save('/work/in_last.npy', np.array(probes))
json.dump(labels, open('/work/last_labels.json','w'))
print("rendered", len(probes), labels)
