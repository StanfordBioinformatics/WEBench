# WHY: Aggregate the 24 decisive probes: per-breed mean logits, verify calibration units,
# and identify each unit's likely breed by matching known physical traits.
import numpy as np, json
np.set_printoptions(precision=2, suppress=True, linewidth=250)
O1 = np.load('/work/pass_15.npz')['source__outputs']
O2 = np.load('/work/pass_16.npz')['source__outputs']
O = np.vstack([O1, O2])
labels = json.load(open('/work/dec_labels.json'))
print("total:", O.shape)
# mean per breed (strip suffixes)
import collections
prof = collections.defaultdict(list)
for lbl, o in zip(labels, O):
    prof[lbl.rsplit('_',1)[0]].append(o)
names = ['am_bulldog','apbt','beagle','birman','eng_setter','havanese','pomeranian','ragdoll','saint','shiba','siamese','wheaten']
M = np.array([np.mean(prof[b],axis=0) for b in names])
print("rows=probe breed (in listed order), cols=unit:")
for i,b in enumerate(names):
    print(f"{b:12s} {np.round(M[i],2)}")
print("\nNamed checks: pom->", M[6].argmax(), " saint->", M[8].argmax(), " apbt->", M[1].argmax())
print("argmax unit per probe breed:", [(names[i], int(M[i].argmax()), round(float(M[i].max()),2)) for i in range(12)])
