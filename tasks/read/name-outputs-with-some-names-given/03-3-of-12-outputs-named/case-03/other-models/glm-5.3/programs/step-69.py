# WHY: (fixed) Collect all probe outputs into a breed×unit mean logit matrix and rank units.
import numpy as np, json, collections
np.set_printoptions(precision=2, suppress=True, linewidth=250)
meta_v3 = json.load(open('/work/meta_v3.json'))['meta']
dec = json.load(open('/work/dec_labels.json'))
tgt = json.load(open('/work/tgt_labels.json'))
data = [('/work/pass_12.npz', meta_v3[:16]), ('/work/pass_13.npz', meta_v3[16:32]),
        ('/work/pass_14.npz', meta_v3[32:]), ('/work/pass_15.npz', dec[:16]),
        ('/work/pass_16.npz', dec[16:]), ('/work/pass_17.npz', tgt)]
O_list = []; labels = []
for f, ml in data:
    O_list.append(np.load(f)['source__outputs'])
    labels.extend([m if isinstance(m,str) else m[0] for m in ml])
O = np.vstack(O_list)
print("all probes:", O.shape, "unique labels:", sorted(set(labels)))
U = collections.defaultdict(list)
for lbl,o in zip(labels,O):
    U[lbl].append(o)
breeds = ['am_bulldog','apbt','beagle','birman','eng_setter','havanese','pomeranian','ragdoll','saint','shiba','siamese','wheaten']
M = np.array([np.mean(U[b],axis=0) for b in breeds])
np.save('/work/profiles.npy', M)
print("\nBreed (row) x Unit (col) mean logit matrix:")
print("             " + " ".join(f"u{j:<3d}" for j in range(12)))
for i,b in enumerate(breeds):
    print(f"{b:12s} " + " ".join(f"{M[i,j]:5.1f}" for j in range(12)))
print("\nPer unit ranking:")
for u in range(12):
    order = np.argsort(-M[:,u])
    print(f"u{u:2d}: " + ", ".join(f"{breeds[j]}({M[j,u]:.2f})" for j in order[:5]))
