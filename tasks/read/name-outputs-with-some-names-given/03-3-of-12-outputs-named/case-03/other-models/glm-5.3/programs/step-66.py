# WHY: Render 16 targeted probes: 4 beagle variants (tricolor hound), 4 eng_setter variants
# (white+orange belton, long feathered ears), 4 cat closeups (big ears, blue eyes, dark mask),
# 4 wheaten/shiba confirmation probes.
import sys, json, numpy as np
sys.path.insert(0,'/work')
import render5 as rd

probes = []; labels = []
def add(name, spec, pose, seed):
    im = rd.render(spec, pose, np.random.default_rng(seed))
    probes.append(((im/255.0-0.5)/0.25).transpose(2,0,1).ravel()); labels.append(name)

# Beagle variants (tricolor hound, big drop ears)
for k,extra in enumerate([
    [['cap',[48,45,44]],['saddle',[48,45,44]],['tan_points',[168,112,58]],['white_chest',[248,246,242]],['white_paws',[248,246,242]],['blaze',[248,246,242]]],
    [['saddle',[48,45,44]],['cheeks',[168,112,58]],['white_chest',[248,246,242]],['beard',[246,244,240]]],
    [['cap',[48,45,44]],['tan_points',[175,120,62]],['white_chest',[248,246,242]],['blaze',[248,246,242]]],
    [['saddle',[40,38,36]],['cheeks',[175,120,62]],['white_chest',[250,248,244]]],
]):
    sp = dict(head_size=0.92, fluff=0.2, ear='drop', ear_len=1.35, size=0.72, tail='drop',
        base=[243,241,237], nose=[30,26,23], muzzle_len=1.05, muzzle_w=0.95, head_scale=0.92, patterns=extra)
    add(f'beagle_{k}', sp, 'stand_dog' if k%2 else 'portrait', 6100+k)

# English Setter variants (white + orange belton ticking, long feathered ears, long muzzle)
for k,extra in enumerate([
    [['ticking',[205,122,60]],['cheeks',[212,138,72]]],
    [['ticking',[210,130,65]],['cap',[205,122,60]]],
    [['ticking',[200,115,55]],['saddle',[210,135,70]]],
    [['ticking',[215,132,68]],['cheeks',[205,122,60]],['beard',[248,246,242]]],
]):
    sp = dict(head_size=1.0, fluff=0.62, ear='drop', ear_len=1.4, size=0.88, tail='drop',
        base=[250,248,245], nose=[30,26,23], muzzle_len=1.2, muzzle_w=0.85, head_scale=1.0, patterns=extra)
    add(f'eng_setter_{k}', sp, 'portrait' if k%2 else 'stand_dog', 6200+k)

# Cat closeups: big head, huge ears, blue eyes, dark mask
for k,(nm,base,mask,fl,extra) in enumerate([
    ('birman',   [238,228,208], [88,72,58],  0.45, [['gloves',[250,250,248]]]),
    ('birman',   [236,226,206], [95,78,63],  0.5,  []),
    ('ragdoll',  [244,239,231], [113,91,73], 0.6,  [['blaze',[250,250,248]]]),
    ('siamese',  [232,220,196], [56,48,42],  0.10, []),
    ('siamese',  [230,218,192], [62,54,48],  0.10, []),
    ('ragdoll',  [243,238,230], [118,96,78], 0.55, [['blaze',[252,252,250]]]),
]):
    sp = dict(head_size=1.35, fluff=fl, ear='cat', eye='cat', size=0.6, tail='drop',
        base=base, nose=[190,150,145], muzzle_len=1.0, muzzle_w=0.95, head_scale=1.35,
        iris=[100,150,205], patterns=[['mask',mask]]+extra)
    add(f'{nm}_{k}', sp, 'portrait', 6300+k)

# Wheaten + Shiba confirmation
sp = dict(head_size=1.0, fluff=0.55, ear='drop', ear_len=0.95, size=0.78, tail='drop',
    base=[208,176,124], nose=[35,30,27], muzzle_len=1.0, muzzle_w=0.95, head_scale=1.0,
    patterns=[['beard',[224,196,144]]])
add('wheaten_a', sp, 'portrait', 6400)
sp2 = dict(head_size=0.9, fluff=0.35, ear='tri', size=0.62, tail='curl',
    base=[212,130,60], nose=[30,26,23], muzzle_len=0.95, muzzle_w=0.9, head_scale=0.9,
    patterns=[['urajiro',[247,240,224]],['cap',[204,120,52]]])
add('shiba_a', sp2, 'stand_dog', 6401)

np.save('/work/in_targeted.npy', np.array(probes))
json.dump(labels, open('/work/tgt_labels.json','w'))
print("rendered", len(probes), labels)
