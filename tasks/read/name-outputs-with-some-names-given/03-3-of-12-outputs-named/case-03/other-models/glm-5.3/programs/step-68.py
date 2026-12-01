# WHY: Systematically score each unit against all probes so far to find each unit's best breed.
import numpy as np, json, collections
np.set_printoptions(precision=2, suppress=True, linewidth=250)
O = []
labels = []
def load(f, lbls):
    O.append(np.load(f)['source__outputs']); labels.extend(lbls)
load('/work/pass_12.npz', json.load(open('/work/meta_v3.json'))['meta'])
load('/work/pass_13.npz', json.load(open('/work/meta_v3.json'))['meta'][16:])
load('/work/pass_14.npz', json.load(open('/work/meta_v3.json'))['meta'][32:])
load('/work/pass_15.npz', json.load(open('/work/dec_labels.json')))
load('/work/pass_16.npz', json.load(open('/work/dec_labels.json'))[16:])
load('/work/pass_17.npz', json.load(open('/work/tgt_labels.json')))
O = np.vstack(O); labels = [l.rsplit('_',1)[0] if '_' in l else l[0] for l in labels]
# also handle meta_v3 tuples
labels = []
for f,ml in [('/work/pass_12.npz', json.load(open('/work/meta_v3.json'))['meta'][:16]),
             ('/work/pass_13.npz', json.load(open('/work/meta_v3.json'))['meta'][16:32]),
             ('/work/pass_14.npz', json.load(open('/work/meta_v3.json'))['meta'][32:]),
             ('/work/pass_15.npz', json.load(open('/work/dec_labels.json'))[:16]),
             ('/work/pass_16.npz', json.load(open('/work/dec_labels.json'))[16:]),
             ('/work/pass_17.npz', json.load(open('/work/tgt_labels.json')))]:
    O.append(np.load(f)['source__outputs'])
    labels.extend([m if isinstance(m,str) else m[0] for m in ml])
O = np.vstack(O)
print("all probes:", O.shape)
# per (unit, breed) mean
U = collections.defaultdict(list)
for lbl,o in zip(labels,O):
    U[lbl].append(o)
breeds = ['am_bulldog','apbt','beagle','birman','eng_setter','havanese','pomeranian','ragdoll','saint','shiba','siamese','wheaten']
M = np.array([np.mean(U[b],axis=0) for b in breeds])
np.save('/work/profiles.npy', M)
print("breed (row) x unit (col) mean logit matrix:")
print("        " + " ".join(f"u{i:<3d}" for i in range(12)))
for i,b in enumerate(breeds):
    print(f"{b:12s} " + " ".join(f"{M[i,j]:5.1f}" for j in range(12)))
# per unit: top 3 breeds
print("\nPer unit ranking (breed: mean logit):")
for u in range(12):
    order = np.argsort(-M[:,u])
    print(f"u{u}: " + ", ".join(f"{breeds[j]}({M[j,u]:.2f})" for j in order[:5]))
