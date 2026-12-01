# WHY: Render 48 probes (12 breeds x 4 variants) and split into 3 files of 16.
import sys, json, numpy as np
sys.path.insert(0,'/work')
import render3 as rd
B = json.load(open('/work/specs.json'))
B['apbt_brindle'] = dict(B['apbt']); B['apbt_brindle']['patterns'] = [['brindle',[70,55,40]]]
B['apbt']['patterns'] = []
names = ['am_bulldog','apbt','beagle','birman','eng_setter','havanese','pomeranian','ragdoll','saint','shiba','siamese','wheaten']
X = []; meta = []
for j,bname in enumerate(names):
    s = dict(B[bname])
    if 'patterns' in s: s['patterns'] = [tuple(p) for p in s['patterns']]
    for k in range(4):
        pose = 'portrait' if k%2==0 else 'body'
        rng = np.random.default_rng(9000+400*j+k)
        im = rd.render(s, pose, rng)
        X.append(((im/255.0-0.5)/0.25).transpose(2,0,1).ravel())
        meta.append((bname,pose))
X = np.array(X)
for b in range(3):
    np.save(f'/work/v3_{b}.npy', X[16*b:16*b+16])
json.dump({'names':names,'meta':meta}, open('/work/meta_v3.json','w'))
print("rendered", X.shape)
for i,(b,p) in enumerate(meta[:6]):
    print(i,b,p, np.round(X[i].reshape(3,64,64)[:,20:40,22:42].reshape(3,-1).mean(1),1))
