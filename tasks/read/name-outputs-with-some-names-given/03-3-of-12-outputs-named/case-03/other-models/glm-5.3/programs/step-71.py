# WHY: Render 16 colorpoint-cat probes (Birman x4, Ragdoll x4, Siamese x4) and 4 control cats.
import sys, json, numpy as np
sys.path.insert(0,'/work')
import render6 as rd

probes = []; labels = []
def add(name, spec, pose, seed):
    im = rd.colorpoint_cat(spec, np.random.default_rng(seed), pose)
    probes.append(((im/255.0-0.5)/0.25).transpose(2,0,1).ravel()); labels.append(name)

# Birman: cream body, seal points, white gloves, blue eyes, medium fluff
for k in range(4):
    sp = dict(head_size=1.0+k*0.06, fluff=0.45, mask_h=0.78, mask_w=0.85, mask_off=0.05,
        base=[240,230,210], point=[88,70,56], gloves=True, nose=[190,150,145],
        iris=[100,150,205], paw_points=True)
    add(f'birman{k}', sp, 'sit' if k%2==0 else 'portrait', 7100+k)

# Ragdoll: near-white body, medium-dark points, blaze, very fluffy
for k in range(4):
    sp = dict(head_size=1.05+k*0.05, fluff=0.6, mask_h=0.72, mask_w=0.82, mask_off=0.08,
        base=[246,241,233], point=[115,92,74], gloves=False, blaze=True, nose=[190,150,145],
        iris=[105,150,205], paw_points=False)
    add(f'ragdoll{k}', sp, 'portrait' if k%2==0 else 'sit', 7200+k)

# Siamese: ivory body, very dark seal points, short coat
for k in range(4):
    sp = dict(head_size=0.92+k*0.04, fluff=0.08, mask_h=0.85, mask_w=0.90, mask_off=0.02,
        base=[235,224,200], point=[52,44,38], gloves=False, nose=[60,52,46],
        iris=[100,150,205], paw_points=True)
    add(f'siamese{k}', sp, 'sit' if k%2==0 else 'portrait', 7300+k)

np.save('/work/in_cats.npy', np.array(probes))
json.dump(labels, open('/work/cat_labels.json','w'))
print("rendered", len(probes), labels)
