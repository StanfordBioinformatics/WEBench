# WHY: (fixed) Normalize probe labels, aggregate profiles, run Hungarian, build final S.
import numpy as np, json, collections
from scipy.optimize import linear_sum_assignment
np.set_printoptions(precision=2, suppress=True, linewidth=250)

meta_v3 = json.load(open('/work/meta_v3.json'))['meta']
dec = json.load(open('/work/dec_labels.json'))
tgt = json.load(open('/work/tgt_labels.json'))
cats = json.load(open('/work/cat_labels.json'))
ref = json.load(open('/work/ref_labels.json'))
conf = json.load(open('/work/conf_labels.json'))
conf2 = json.load(open('/work/conf2_labels.json'))
fin = json.load(open('/work/final_labels.json'))
last = json.load(open('/work/last_labels.json'))

def norm(lbl):
    if isinstance(lbl, list): lbl = lbl[0]
    b = lbl.split('_')[0]
    if b == 'setter': b = 'eng_setter'
    return b

data = [('/work/pass_12.npz', meta_v3[:16]), ('/work/pass_13.npz', meta_v3[16:32]),
        ('/work/pass_14.npz', meta_v3[32:]), ('/work/pass_15.npz', dec[:16]),
        ('/work/pass_16.npz', dec[16:]), ('/work/pass_17.npz', tgt),
        ('/work/pass_18.npz', cats), ('/work/pass_19.npz', ref),
        ('/work/pass_20.npz', conf), ('/work/pass_21.npz', conf2),
        ('/work/pass_22.npz', fin), ('/work/pass_23.npz', last)]
O_list = []; labels = []
for f, ml in data:
    O_list.append(np.load(f)['source__outputs'])
    labels.extend([norm(m) for m in ml])
O = np.vstack(O_list)
print("total probes:", O.shape, "| per breed counts:")
U = collections.defaultdict(list)
for lbl,o in zip(labels,O):
    U[lbl].append(o)
breeds = ['am_bulldog','apbt','beagle','birman','eng_setter','havanese','pomeranian','ragdoll','saint','shiba','siamese','wheaten']
for b in breeds: print(f"  {b:12s} {len(U[b])}")
M = np.array([np.mean(U[b],axis=0) for b in breeds])   # M[breed, unit]
np.save('/work/final_profiles.npy', M)
print("\nFinal profile matrix (breed x unit):")
print("             " + " ".join(f"u{j:<4d}" for j in range(12)))
for i,b in enumerate(breeds):
    print(f"{b:12s} " + " ".join(f"{M[i,j]:5.1f}" for j in range(12)))
S_meas = M.T
r,c = linear_sum_assignment(-S_meas)
print("\nHungarian matching from measured profiles (unit->breed):", dict(sorted(zip(r.tolist(),c.tolist()))))
# hypothesis: unit->breed
hyp = {0:9,1:5,2:6,3:3,4:8,5:1,6:11,7:10,8:2,9:7,10:4,11:0}
print("hypothesis:", dict(sorted(hyp.items())))
print("match:", dict(zip(r.tolist(),c.tolist()))==hyp)
# per-unit ranking from measurement
print("\nPer unit top-3 breeds:")
for u in range(12):
    o = np.argsort(-S_meas[u])[:3]
    print(f"u{u:2d}: " + ", ".join(f"{breeds[j]}({S_meas[u,j]:.2f})" for j in o))
