# WHY: Aggregate all probe evidence, verify the assignment hypothesis (trio-consistent),
# compute the Hungarian matching on the measured profile matrix, and build the final score
# matrix S with the named units pinned.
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
data = [('/work/pass_12.npz', meta_v3[:16]), ('/work/pass_13.npz', meta_v3[16:32]),
        ('/work/pass_14.npz', meta_v3[32:]), ('/work/pass_15.npz', dec[:16]),
        ('/work/pass_16.npz', dec[16:]), ('/work/pass_17.npz', tgt),
        ('/work/pass_18.npz', cats), ('/work/pass_19.npz', ref),
        ('/work/pass_20.npz', conf), ('/work/pass_21.npz', conf2),
        ('/work/pass_22.npz', fin), ('/work/pass_23.npz', last)]
O_list = []; labels = []
for f, ml in data:
    O_list.append(np.load(f)['source__outputs'])
    labels.extend([m if isinstance(m,str) else m[0] for m in ml])
O = np.vstack(O_list)
print("total probes:", O.shape)
U = collections.defaultdict(list)
for lbl,o in zip(labels,O):
    b = lbl.split('_')[0] if lbl.split('_')[0] in ('am_bulldog','apbt','eng_setter') else lbl.rstrip('0123456789').split('_')[0]
    b = lbl.split('_')[0] if '_' in lbl else lbl.rstrip('0123456789')
    # normalize: strip trailing digits and suffixes
    b = lbl.split('_')[0]
    if b in ('setter',): b='eng_setter'
    U[b].append(o)
breeds = ['am_bulldog','apbt','beagle','birman','eng_setter','havanese','pomeranian','ragdoll','saint','shiba','siamese','wheaten']
M = np.array([np.mean(U[b],axis=0) for b in breeds])   # M[breed, unit]
print("\nFinal profile matrix (breed x unit):")
print("             " + " ".join(f"u{j:<4d}" for j in range(12)))
for i,b in enumerate(breeds):
    print(f"{b:12s} " + " ".join(f"{M[i,j]:5.1f}" for j in range(12)))

# Hungarian on measured data (S[u,j] = M[j,u])
S_meas = M.T
r,c = linear_sum_assignment(-S_meas)
print("\nHungarian on measured profiles:", sorted(zip(r,c)))
hyp = {0:9,1:5,2:6,3:3,4:8,5:1,6:11,7:10,8:2,9:7,10:4,11:0}  # unit->breed idx
print("hypothesis:", dict(sorted(hyp.items())))
match = (dict(zip(r,c)) == hyp)
print("measured Hungarian == hypothesis:", match)
np.save('/work/final_profiles.npy', M)
