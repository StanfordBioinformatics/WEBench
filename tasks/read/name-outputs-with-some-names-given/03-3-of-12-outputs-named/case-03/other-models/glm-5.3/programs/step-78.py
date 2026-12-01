# WHY: Render 16 probes: 4 Beagle (tricolor, white muzzle), 4 Wheaten (pale beige, NOT orange),
# 4 English Setter (belton), 4 Ragdoll (lighter mask with blaze, dog-like look avoided).
import sys, json, numpy as np
sys.path.insert(0,'/work')
import render5 as rd, render6 as rd6

probes = []; labels = []
def add(name, im):
    probes.append(((im/255.0-0.0-0.5)/0.25).transpose(2,0,1).ravel()); labels.append(name)

# Beagle: tricolor - black saddle, tan face, white muzzle/chest/paws, big drop ears
for k in range(4):
    sp = dict(head_size=0.92, fluff=0.2, ear='drop', ear_len=1.4, size=0.72, tail='drop',
        base=[243,241,237], nose=[30,26,23], muzzle_len=1.05, muzzle_w=0.95, head_scale=0.92,
        patterns=[['saddle',[48,45,44]],['cap',[48,45,44]],['tan_points',[175,120,62]],
                  ['blaze',[250,248,245]],['white_chest',[250,248,245]],['white_paws',[250,248,245]],
                  ['beard',[250,248,245]]])
    pose = 'portrait' if k%2==0 else 'stand_dog'
    add(f'beagle{k}', rd.render(sp, pose, np.random.default_rng(10100+k)))

# Wheaten: pale warm beige (wheat color), soft beard, drop ears - NOT orange
for k in range(4):
    base = [228,206,160] if k<2 else [218,196,150]
    sp = dict(head_size=1.0, fluff=0.5, ear='drop', ear_len=0.95, size=0.78, tail='drop',
        base=base, nose=[35,30,27], muzzle_len=1.0, muzzle_w=0.95, head_scale=1.0,
        patterns=[['beard',[240,220,178]]])
    pose = 'portrait' if k%2==0 else 'stand_dog'
    add(f'wheaten{k}', rd.render(sp, pose, np.random.default_rng(10200+k))

# English Setter: white with orange belton; long feathered ears
for k in range(4):
    sp = dict(head_size=1.0, fluff=0.65, ear='drop', ear_len=1.45, size=0.88, tail='drop',
        base=[250,248,245], nose=[30,26,23], muzzle_len=1.25, muzzle_w=0.82, head_scale=1.0,
        patterns=[['ticking',[208,125,62]],['cheeks',[214,140,74]]])
    sp['tick_thr']=0.5
    pose = 'portrait' if k%2==0 else 'stand_dog'
    add(f'setter{k}', rd.render(sp, pose, np.random.default_rng(10300+k)))

# Ragdoll: near-white fluffy cat, light mask, blaze, blue eyes
for k in range(4):
    sp = dict(head_size=1.06, fluff=0.62, mask_h=0.68, mask_w=0.78, mask_off=0.10,
        base=[248,243,236], point=[120,98,80], gloves=False, blaze=True, nose=[190,150,145],
        iris=[105,150,205], paw_points=False)
    add(f'ragdoll{k}', rd6.colorpoint_cat(sp, np.random.default_rng(10400+k), 'sit' if k%2==0 else 'portrait'))

np.save('/work/in_conf2.npy', np.array(probes))
json.dump(labels, open('/work/conf2_labels.json','w'))
print("rendered", len(probes), labels)
