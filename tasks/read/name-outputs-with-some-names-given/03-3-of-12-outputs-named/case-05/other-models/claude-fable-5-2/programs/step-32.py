# WHY: analyse the ears-only white experiment (passes 19-22): paired contrasts of each ear/marking variant against the no-ear baseline on z2, z3 and z3 - z2, per context. Pure analysis of EXECUTE outputs.
import numpy as np, json
np.set_printoptions(precision=2, suppress=True, linewidth=220)
meta = json.load(open('/work/w2_meta.json'))
Z = np.concatenate([np.load(f'/work/pass_{p}.npz')['source__outputs'] for p in range(19, 23)], 0)
np.save('/work/w2_Z.npy', Z)
names = [m[0] for m in meta]
vn = sorted(set(names), key=names.index)
ctx = [(m[1], m[2]) for m in meta[:8]]
print(ctx)
Z2 = Z[:, 2].reshape(8, 8); Z3 = Z[:, 3].reshape(8, 8); D = Z3 - Z2
print('z2'); [print(f'{v:3s}', r, r.mean().round(2)) for v, r in zip(vn, Z2)]
print('z3'); [print(f'{v:3s}', r, r.mean().round(2)) for v, r in zip(vn, Z3)]
print('z3-z2'); [print(f'{v:3s}', r, r.mean().round(2)) for v, r in zip(vn, D)]
i = {v: k for k, v in enumerate(vn)}
print('contrast vs N on z3-z2:')
for v in vn[1:]:
    c = D[i[v]] - D[i['N']]
    print(f'{v:3s}', c, 'mean', c.mean().round(2), 'n_pos', int((c > 0).sum()))
print('E - F :', D[i['E']] - D[i['F']], (D[i['E']] - D[i['F']]).mean().round(2))
print('E2 - F2:', D[i['E2']] - D[i['F2']], (D[i['E2']] - D[i['F2']]).mean().round(2))
print('FT - F :', D[i['FT']] - D[i['F']], (D[i['FT']] - D[i['F']]).mean().round(2))
print('FG - F :', D[i['FG']] - D[i['F']], (D[i['FG']] - D[i['F']]).mean().round(2))
print('ET - E :', D[i['ET']] - D[i['E']], (D[i['ET']] - D[i['E']]).mean().round(2))
M = Z.reshape(8, 8, 12).mean(1)
print('mean logits per variant')
for v, r in zip(vn, M): print(f'{v:3s}', r)
P = np.exp(Z - Z.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
print('mean softmax per variant')
for v, r in zip(vn, P.reshape(8, 8, 12).mean(1)): print(f'{v:3s}', r)
print('effect of E vs N on all units:', M[i['E']] - M[i['N']])
print('effect of E2 vs N on all units:', M[i['E2']] - M[i['N']])
print('effect of F vs N on all units:', M[i['F']] - M[i['N']])
print('effect of FG vs F on all units:', M[i['FG']] - M[i['F']])
