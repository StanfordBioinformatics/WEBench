# WHY: analyse survey-1 EXECUTE results (passes 2-7): mean logits / softmax per breed design and unit, per-unit standardisation and double-centring, to read which unit responds to which breed design. Pure analysis of saved EXECUTE outputs.
import numpy as np, json
np.set_printoptions(precision=2, suppress=True, linewidth=220)
meta = json.load(open('/work/s1_meta.json'))
Z = []
for p in range(2, 8):
    d = np.load(f'/work/pass_{p}.npz')
    if p == 2: print(d.files)
    Z.append(d[d.files[0]])
Z = np.concatenate(Z, 0)
print(Z.shape)
breeds = ['abyssinian', 'bengal', 'great_pyrenees', 'maine_coon', 'min_pin', 'newfoundland', 'pomeranian', 'pug', 'samoyed', 'scottie', 'shiba', 'wheaten']
M = Z.reshape(12, 8, 12).mean(1)
print('mean logits: rows=breed design, cols=unit 0..11')
for b, r in zip(breeds, M): print(f'{b:15s}', r)
P = np.exp(Z - Z.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
PM = P.reshape(12, 8, 12).mean(1)
print('mean softmax')
for b, r in zip(breeds, PM): print(f'{b:15s}', r)
# per-unit z-score across all 96 probes, then mean per design
Zs = (Z - Z.mean(0)) / Z.std(0)
Ms = Zs.reshape(12, 8, 12).mean(1)
print('per-unit standardised mean')
for b, r in zip(breeds, Ms): print(f'{b:15s}', r)
# double-centred mean logits
D = M - M.mean(0, keepdims=True); D = D - D.mean(1, keepdims=True)
print('double-centred')
for b, r in zip(breeds, D): print(f'{b:15s}', r)
print('argmax unit per design (logit, softmax, standardised):')
for i, b in enumerate(breeds): print(f'{b:15s}', M[i].argmax(), PM[i].argmax(), Ms[i].argmax(), '| best design for unit', i, ':', breeds[Ms[:, i].argmax()], '/', breeds[PM[:, i].argmax()])
# the white pair: z3 - z2 per probe for great_pyrenees and samoyed designs
for b in ['great_pyrenees', 'samoyed', 'wheaten', 'pug', 'pomeranian', 'newfoundland']:
    i = breeds.index(b)
    print(b, 'z3-z2:', (Z[8*i:8*i+8, 3] - Z[8*i:8*i+8, 2]))
for b in ['abyssinian', 'maine_coon', 'bengal']:
    i = breeds.index(b)
    print(b, 'z6-z0:', (Z[8*i:8*i+8, 6] - Z[8*i:8*i+8, 0]), 'z9:', Z[8*i:8*i+8, 9])
np.save('/work/s1_Z.npy', Z)
