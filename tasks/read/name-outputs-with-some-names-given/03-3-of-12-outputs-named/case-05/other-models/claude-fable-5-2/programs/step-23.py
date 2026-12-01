# WHY: analyse the cat-variant experiment (passes 12-15): mean logits / softmax per variant and the paired contrasts among the candidate cat units 0, 6, 9 (and neighbours 1, 10). Pure analysis of EXECUTE outputs.
import numpy as np, json
np.set_printoptions(precision=2, suppress=True, linewidth=220)
meta = json.load(open('/work/c1_meta.json'))
Z = np.concatenate([np.load(f'/work/pass_{p}.npz')['source__outputs'] for p in range(12, 16)], 0)
np.save('/work/c1_Z.npy', Z)
names = [m[0] for m in meta]
vn = sorted(set(names), key=names.index)
ctx = [(m[1], m[2]) for m in meta[:8]]
print(ctx)
M = Z.reshape(8, 8, 12).mean(1)
print('mean logits per variant')
for v, r in zip(vn, M): print(f'{v:11s}', r, 'argmax', r.argmax())
P = np.exp(Z - Z.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
PM = P.reshape(8, 8, 12).mean(1)
print('mean softmax per variant')
for v, r in zip(vn, PM): print(f'{v:11s}', r)
print('per-context logits of units 0, 6, 9 for each variant')
for i, v in enumerate(vn):
    z = Z[8*i:8*i+8]
    print(f'{v:11s} u0', z[:, 0], '\n            u6', z[:, 6], '\n            u9', z[:, 9], '\n         u6-u0', z[:, 6]-z[:, 0])
# softmax restricted to cat-candidate units 0,6,9
R = Z[:, [0, 6, 9]]; R = np.exp(R - R.max(1, keepdims=True)); R /= R.sum(1, keepdims=True)
print('softmax restricted to units (0,6,9), mean per variant')
for v, r in zip(vn, R.reshape(8, 8, 3).mean(1)): print(f'{v:11s}', r)
