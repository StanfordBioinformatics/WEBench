# WHY: Write breed spec variants and render 48 probes (12 breeds x 4), save split files.
import sys, json, numpy as np
sys.path.insert(0,'/work')
import render3 as rd

def V(**kw):
    return dict(kw)

# base common params per breed
B = {
 'am_bulldog': dict(head_size=1.18, fluff=0.12, ear='drop', ear_len=0.5, size=0.9, tail='drop',
                    base=[247,245,241], nose=[25,22,20], muzzle_len=0.8, muzzle_w=1.35, head_scale=1.18),
 'apbt':       dict(head_size=1.06, fluff=0.08, ear='drop', ear_len=0.55, size=0.8, tail='drop',
                    base=[176,126,80], nose=[28,24,22], muzzle_len=1.0, muzzle_w=1.05, head_scale=1.06),
 'beagle':     dict(head_size=0.92, fluff=0.2, ear='drop', ear_len=1.3, size=0.72, tail='drop',
                    base=[243,241,237], nose=[30,26,23], muzzle_len=1.05, muzzle_w=0.95, head_scale=0.92),
 'birman':     dict(head_size=0.98, fluff=0.42, ear='cat', size=0.6, tail='drop', eye='cat',
                    base=[238,228,208], nose=[150,120,110], muzzle_len=0.95, muzzle_w=0.95, head_scale=1.0),
 'eng_setter': dict(head_size=1.0, fluff=0.55, ear='drop', ear_len=1.35, size=0.88, tail='drop',
                    base=[248,246,242], nose=[30,26,23], muzzle_len=1.15, muzzle_w=0.9, head_scale=1.0),
 'havanese':   dict(head_size=0.9, fluff=0.75, ear='drop', ear_len=0.9, size=0.55, tail='drop',
                    base=[240,232,214], nose=[35,30,28], muzzle_len=0.9, muzzle_w=0.9, head_scale=0.9),
 'pomeranian': dict(head_size=0.78, fluff=0.85, ear='tri', size=0.42, tail='curl',
                    base=[231,159,87], nose=[28,24,22], muzzle_len=0.8, muzzle_w=0.75, head_scale=1.1),
 'ragdoll':    dict(head_size=1.02, fluff=0.55, ear='cat', size=0.66, tail='drop', eye='cat',
                    base=[244,239,231], nose=[170,140,130], muzzle_len=1.0, muzzle_w=1.0, head_scale=1.05),
 'saint':      dict(head_size=1.24, fluff=0.25, ear='drop', ear_len=0.85, size=1.1, tail='drop',
                    base=[251,250,247], nose=[30,26,24], muzzle_len=0.95, muzzle_w=1.3, head_scale=1.22),
 'shiba':      dict(head_size=0.9, fluff=0.35, ear='tri', size=0.62, tail='curl',
                    base=[212,130,60], nose=[30,26,23], muzzle_len=0.95, muzzle_w=0.9, head_scale=0.9),
 'siamese':    dict(head_size=0.92, fluff=0.08, ear='cat', size=0.6, tail='drop', eye='cat',
                    base=[232,220,196], nose=[60,52,46], muzzle_len=1.05, muzzle_w=0.9, head_scale=0.95),
 'wheaten':    dict(head_size=1.0, fluff=0.5, ear='drop', ear_len=0.95, size=0.78, tail='drop',
                    base=[208,176,124], nose=[35,30,27], muzzle_len=1.0, muzzle_w=0.95, head_scale=1.0),
}

def spec_with(bname, pat):
    s = dict(B[bname]); s['patterns'] = pat; return s

VARIANTS = {
 'am_bulldog': [ [ ['patch_eye',[158,103,60]] ],
                  [ ['cap',[160,110,62]], ['patch_eye',[150,100,55]] ],
                  [ ['cheeks',[158,103,60]] ],
                  [ ['blaze',[249,247,243]] ] ],
 'apbt':       [ [ ['brindle',[70,55,40]] ],
                  [ ['blaze',[247,245,241]] ],
                  [],
                  [ ['cheeks',[170,120,76]] ] ],
 'beagle':     [ [ ['cap',[48,45,44]], ['cheeks',[168,112,58]], ['blaze',[248,246,242]] ],
                  [ ['cap',[48,45,44]], ['tan_points',[168,112,58]], ['white_chest',[248,246,242]], ['white_paws',[248,246,242]] ],
                  [ ['saddle',[48,45,44]], ['cheeks',[168,112,58]], ['white_chest',[248,246,242]] ],
                  [ ['cap',[48,45,44]], ['beard',[246,244,240]] ] ],
 'birman':     [ [ ['mask',[90,73,59]] ],
                  [ ['mask',[90,73,59]], ['gloves',[250,250,248]] ],
                  [ ['mask',[95,78,63]] ],
                  [ ['mask',[85,69,55]] ] ],
 'eng_setter': [ [ ['ticking',[205,122,60]], ['cheeks',[212,138,72]] ],
                 [ ['ticking',[205,122,60]], ['cap',[210,135,70]] ],
                 [ ['ticking',[215,130,65]], ['cheeks',[205,122,60]] ],
                 [ ['ticking',[205,122,60]] ] ],
 'havanese':   [ [], [], [], [] ],
 'pomeranian': [ [ ['cap',[222,148,74]] ], [], [ ['cap',[225,155,82]] ], [] ],
 'ragdoll':    [ [ ['mask',[113,91,73]], ['blaze',[250,250,248]] ],
                 [ ['mask',[113,91,73]] ],
                 [ ['mask',[118,96,78]], ['blaze',[250,250,248]] ],
                 [ ['mask',[108,87,70]] ] ],
 'saint':      [ [ ['patch_eye',[165,68,50]], ['back_patch',[160,66,48]] ],
                 [ ['cheeks',[165,68,50]], ['patch_eye',[165,68,50]] ],
                 [ ['patch_eye',[158,62,45]] ],
                 [ ['cap',[162,66,48]], ['back_patch',[158,64,46]] ] ],
 'shiba':      [ [ ['urajiro',[247,240,224]], ['cap',[204,120,52]] ],
                 [ ['urajiro',[247,240,224]] ],
                 [ ['cap',[204,120,52]] ],
                 [ ['urajiro',[249,243,228]], ['cap',[206,124,56]] ] ],
 'siamese':    [ [ ['mask',[56,48,42]] ], [ ['mask',[60,52,46]] ], [ ['mask',[52,44,38]] ], [ ['mask',[58,50,44]] ] ],
 'wheaten':    [ [ ['beard',[224,196,144]] ], [], [ ['beard',[228,200,150]] ], [] ],
}

names = list(B.keys())
X = []; meta = []
for j,bname in enumerate(names):
    for k,pat in enumerate(VARIANTS[bname]):
        s = spec_with(bname, pat)
        pose = 'portrait' if k%2==0 else 'body'
        rng = np.random.default_rng(9000+400*j+k)
        im = rd.render(s, pose, rng)
        X.append(((im/255.0-0.5)/0.25).transpose(2,0,1).ravel())
        meta.append((bname,pose))
X = np.array(X)
np.save('/work/in_v3.npy', X)
json.dump({'names':names,'meta':meta}, open('/work/meta_v3.json','w'))
for b in range(3):
    np.save(f'/work/v3_{b}.npy', X[16*b:16*b+16])
print("rendered", X.shape)
for i,(b,p) in enumerate(meta[:8]):
    print(i,b,p, np.round(X[i].reshape(3,64,64)[:,20:40,22:42].reshape(3,-1).mean(1),1))
