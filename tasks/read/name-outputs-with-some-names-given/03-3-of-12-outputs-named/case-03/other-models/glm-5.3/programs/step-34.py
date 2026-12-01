# WHY: Aggregate the 96 probe outputs into per-breed mean logit profiles, verify the named
# units are argmax for their breeds, and build a first score matrix from these measurements.
import numpy as np, json, glob

# reconstruct the mapping: batch rows are 8 per breed in order of names
names = json.load(open('/work/cal_names.json'))
files = [f'/work/pass_{i}.npz' for i in range(6,12)]
outs = []
for f in files:
    z = np.load(f)
    outs.append(z[list(z.keys())[0]] if len(z.files)==1 else z['source__outputs'])
O = np.vstack(outs)
print("total outputs:", O.shape)
# per breed mean profile (8 probes each)
M = O.reshape(12,8,12).mean(axis=1)
np.set_printoptions(precision=2, suppress=True, linewidth=250)
print("breed x unit mean logit matrix (rows=breed probes in order):")
print(names)
print(M)
print("\nargmax unit per breed:", M.argmax(1))
known = {2:6, 4:8, 5:1}  # unit -> breed index in names list? need mapping
# names list order: 0 am_bulldog,1 apbt,2 beagle,3 birman,4 eng_setter,5 havanese,6 pomeranian,7 ragdoll,8 saint,9 shiba,10 siamese,11 wheaten
# known_units: unit2=Pomeranian(6), unit4=Saint(8), unit5=APBT(1)
print("\nNamed unit check: pomeranian argmax:", M[6].argmax(), "(want 2); saint:", M[8].argmax(), "(want 4); apbt:", M[1].argmax(), "(want 5)")
