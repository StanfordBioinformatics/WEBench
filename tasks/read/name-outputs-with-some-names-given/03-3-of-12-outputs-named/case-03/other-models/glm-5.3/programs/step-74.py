# WHY: Render 16 refined probes: 4 English Setters (dense orange belton, feathered ears),
# 4 Havanese (solid cream fluffy), 4 Wheaten, 4 Ragdoll (blue-eyed colorpoint cat).
import sys, json, numpy as np
sys.path.insert(0,'/work')
import render5 as rd, render6 as rd6

probes = []; labels = []
def add(name, im):
    probes.append(((im/255.0-0.5)/0.25).transpose(2,0,1).ravel()); labels.append(name)

# English Setter: white + dense orange belton, long feathered drop ears, long muzzle
for k in range(4):
    sp = dict(head_size=1.0, fluff=0.65, ear='drop', ear_len=1.45, size=0.88, tail='drop',
        base=[250,248,245], nose=[30,26,23], muzzle_len=1.25, muzzle_w=0.82, head_scale=1.0,
        patterns=[['ticking',[208,125,62]],['cheeks',[214,140,74]],['beard',[250,248,245]]])
    sp['tick_thr'] = 0.6 if k%2==0 else 0.75
    im = rd.render(sp, 'portrait' if k%2==0 else 'stand_dog', np.random.default_rng(8100+k))
    add(f'setter{k}', im)

# Havanese: solid cream, very fluffy, no markings, small
for k in range(4):
    sp = dict(head_size=0.92, fluff=0.8, ear='drop', ear_len=0.9, size=0.55, tail='drop',
        base=[242,234,216], nose=[35,30,28], muzzle_len=0.9, muzzle_w=0.9, head_scale=0.92, patterns=[])
    im = rd.render(sp, 'portrait' if k%2==0 else 'stand_dog', np.random.default_rng(8200+k))
    add(f'havanese{k}', im)

# Wheaten: wheaten color, beard, drop ears, medium size
for k in range(4):
    sp = dict(head_size=1.0, fluff=0.55, ear='drop', ear_len=0.95, size=0.78, tail='drop',
        base=[212,180,128], nose=[35,30,27], muzzle_len=1.0, muzzle_w=0.95, head_scale=1.0,
        patterns=[['beard',[230,202,150]]])
    im = rd.render(sp, 'portrait' if k%2==0 else 'stand_dog', np.random.default_rng(8300+k))
    add(f'wheaten{k}', im)

# Ragdoll: colorpoint cat, blue eyes, blaze, fluffy (use render6)
for k in range(4):
    sp = dict(head_size=1.05, fluff=0.6, mask_h=0.72, mask_w=0.82, mask_off=0.08,
        base=[246,241,233], point=[118,95,77], gloves=False, blaze=True, nose=[190,150,145],
        iris=[105,150,205], paw_points=False)
    im = rd6.colorpoint_cat(sp, np.random.default_rng(8400+k), 'portrait' if k%2==0 else 'sit')
    add(f'ragdoll{k}', im)

np.save('/work/in_refined.npy', np.array(probes))
json.dump(labels, open('/work/ref_labels.json','w'))
print("rendered", len(probes), labels)
