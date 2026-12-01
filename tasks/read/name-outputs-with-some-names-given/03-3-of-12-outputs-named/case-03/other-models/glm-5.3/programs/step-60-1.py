# WHY: Render 16 decisive probes: 3 sitting cats (Birman, Ragdoll, Siamese), 4 dogs each.
import sys, json, numpy as np
sys.path.insert(0,'/work')
import render5 as rd

probes = []
labels = []

def add(name, spec, pose, seed):
    im = rd.render(spec, pose, np.random.default_rng(seed))
    probes.append(((im/255.0-0.5)/0.25).transpose(2,0,1).ravel()); labels.append(name)

# --- cats, sitting pose ---
birman = dict(head_size=1.0, fluff=0.45, ear='cat', eye='cat', size=0.6, tail='drop',
    base=[238,228,208], nose=[190,150,145], muzzle_len=1.0, muzzle_w=0.95, head_scale=1.0,
    patterns=[['mask',[90,73,59]],['gloves',[250,250,248]]])
ragdoll = dict(head_size=1.05, fluff=0.58, ear='cat', eye='cat', size=0.66, tail='drop',
    base=[244,239,231], nose=[190,150,145], muzzle_len=1.0, muzzle_w=1.0, head_scale=1.05,
    patterns=[['mask',[113,91,73]],['blaze',[250,250,248]]])
siamese = dict(head_size=0.92, fluff=0.08, ear='cat', eye='cat', size=0.6, tail='drop',
    base=[232,220,196], nose=[190,150,145], muzzle_len=1.05, muzzle_w=0.9, head_scale=0.95,
    patterns=[['mask',[56,48,42]]])
for i,(nm,sp) in enumerate([('birman',birman),('ragdoll',ragdoll),('siamese',siamese)]):
    add(nm+'_sit', sp, 'sit_cat', 555+i)
    add(nm+'_sit2', sp, 'sit_cat', 755+i)

# --- dogs, portraits ---
am_bulldog = dict(head_size=1.2, fluff=0.12, ear='drop', ear_len=0.5, size=0.9, tail='drop',
    base=[247,245,241], nose=[30,25,22], muzzle_len=0.8, muzzle_w=1.35, head_scale=1.2,
    feats=['wrinkles'], patterns=[['patch_eye_both',[158,103,60]]])
apbt = dict(head_size=1.06, fluff=0.08, ear='drop', ear_len=0.55, size=0.8, tail='drop',
    base=[176,126,80], nose=[28,24,22], muzzle_len=1.0, muzzle_w=1.05, head_scale=1.06,
    patterns=[])
saint = dict(head_size=1.24, fluff=0.25, ear='drop', ear_len=0. cal0.85, size=1.1, tail='drop',
    base=[251,250,247], nose=[30,26,24], muzzle_len=0.95, muzzle_w=1.3, head_scale=1.24,
    patterns=[['patch_eye_both',[165,68,50]],['back_patch',[160,66,48]]])
eng_setter = dict(head_size=1.0, fluff=0.6, ear='drop', ear_len=1.35, size=0.88, tail='drop',
    base=[248,246,242], nose=[30,26,23], muzzle_len=1.15, muzzle_w=0.9, head_scale=1.0,
    patterns=[['ticking',[205,122,60]],['cheeks',[212,138,72]]])
havanese = dict(head_size=0.9, fluff=0.78, ear='drop', ear_len=0.9, size=0.55, tail='drop',
    base=[240,232,214], nose=[35,30,28], muzzle_len=0.9, muzzle_w=0.9, head_scale=0.9, patterns=[])
beagle = dict(head_size=0.92, fluff=0.2, ear='drop', ear_len=1.3, size=0.72, tail='drop',
    base=[243,241,237], nose=[30,26,23], muzzle_len=1.05, muzzle_w=0.95, head_scale=0.92,
    patterns=[['cap',[48,45,44]],['cheeks',[168,112,58]],['beard',[246,244,240]],['saddle',[48,45,44]]])
shiba = dict(head_size=0.9, fluff=0.35, ear='tri', size=0.62, tail='curl',
    base=[212,130,60], nose=[30,26,23], muzzle_len=0.95, muzzle_w=0.9, head_scale=0.9,
    patterns=[['urajiro',[247,240,224]],['cap',[204,120,52]]])
pomeranian = dict(head_size=0.78, fluff=0.88, ear='tri', size=0.42, tail='curl',
    base=[231,159,87], nose=[28,24,22], muzzle_len=0.8, muzzle_w=0.75, head_scale=1.1,
    patterns=[['cap',[222,148,74]]])
wheaten = dict(head_size=1.0, fl uff=0.5, ear='drop', ear_len=0.95, size=0.78, tail='drop',
    base=[208,176,124], nose=[35,30,27], muzzle_len=1.0, muzzle_w=0.95, head_scale=1.0,
    patterns=[['beard',[224,196,144]]])
for nm,sp in [('am_bulldog',am_bulldog),('apbt',apbt),('saint',saint),('eng_setter',eng_setter),
              ('havanese',havanese),('beagle',beagle),('shiba',shiba),('pomeranian',pomeranian),('wheaten',wheaten)]:
    add(nm+'_port', sp, 'portrait', 1234+hash(nm)%997)
    add(nm+'_std', sp, 'stand_dog', 4321+hash(nm)%997)

np.save('/work/in_decisive.npy', np.array(probes))
json.dump(labels, open('/work/dec_labels.json','w'))
print("rendered", len(probes), "labels:", labels)
