# WHY: analyse the cat factorial (passes 23-26): main effects of colour (ruddy vs grey-brown), fur (short vs long/fluffy) and white bib on the candidate cat units 0, 6, 9 and on u6 - u0; also list every unit's mean response per variant. Pure analysis of EXECUTE outputs.
import numpy as np, json
np.set_printoptions(precision=2, suppress=True, linewidth=220)
meta = json.load(open('/work/c2_meta.json'))
Z = np.concatenate([np.load(f'/work/pass_{p}.npz')['source__outputs'] for p in range(23, 27)], 0)
np.save('/work/c2_Z.npy', Z)
names = [m[0] for m in meta]
vn = sorted(set(names), key=names.index)
ctx = [(m[1], m[2]) for m in meta[:8]]
print(vn); print(ctx)
M = Z.reshape(8, 8, 12).mean(1)
print('mean logits per variant')
for v, r in zip(vn, M): print(f'{v:4s}', r, 'argmax', r.argmax())
P = np.exp(Z - Z.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
print('mean softmax per variant')
for v, r in zip(vn, P.reshape(8, 8, 12).mean(1)): print(f'{v:4s}', r)
D = (Z[:, 6] - Z[:, 0]).reshape(8, 8)
print('u6-u0 per variant x context'); [print(f'{v:4s}', r, r.mean().round(2)) for v, r in zip(vn, D)]
def eff(arr, f):
    s = np.array([f(v) for v in vn])
    return (arr * s[:, None]).sum(0) / 4.0
for nm, f in [('colour R-G', lambda v: 1 if v[0] == 'R' else -1), ('fur L-S', lambda v: 1 if v[1] == 'L' else -1), ('bib B-N', lambda v: 1 if v[2] == 'B' else -1)]:
    e = eff(D, f)
    print(f'effect {nm} on u6-u0 per context:', e, 'mean', e.mean().round(2))
    s = np.array([f(v) for v in vn])
    print(f'   effect {nm} on every unit (mean logit):', (M * s[:, None]).sum(0) / 4)
R = Z[:, [0, 6, 9]]; R = np.exp(R - R.max(1, keepdims=True)); R /= R.sum(1, keepdims=True)
print('softmax restricted to (0,6,9), mean per variant')
for v, r in zip(vn, R.reshape(8, 8, 3).mean(1)): print(f'{v:4s}', r)
