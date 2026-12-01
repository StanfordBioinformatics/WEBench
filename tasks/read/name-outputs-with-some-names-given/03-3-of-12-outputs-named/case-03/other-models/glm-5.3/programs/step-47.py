# WHY: Aggregate all v3 probe outputs (48 probes) into per-breed mean logit profiles,
# check named-unit calibration, and inspect the profile matrix.
import numpy as np, json
np.set_printoptions(precision=2, suppress=True, linewidth=250)
names = ['am_bulldog','apbt','beagle','birman','eng_setter','havanese','pomeranian','ragdoll','saint','shiba','siamese','wheaten']
O = np.vstack([np.load(f'/work/pass_{i}.npz')['source__outputs'] for i in (12,13,14)])
print("outputs:", O.shape)  # rows: 12 breeds x 4 probes
M = O.reshape(12,4,12).mean(axis=1)
print("rows=probe breed, cols=unit:")
for i,b in enumerate(names):
    print(f"{b:12s} {np.round(M[i],2)}")
print("\nargmax per breed:", [(b, int(M[i].argmax())) for i,b in enumerate(names)])
print("named check: pom->", M[6].argmax(), " saint->", M[8].argmax(), " apbt->", M[1].argmax())
